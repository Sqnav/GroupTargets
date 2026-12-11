"""Optional adapter for a local official FastWAM/Wan2.2 checkout and weights.

No GroupTargets detector, B2/G2, tracker, text model, or network download is used.
The Video VAE is frozen; Video/Action DiTs train by default. This backend needs
the external package's dependencies and substantial accelerator memory. Missing
source, dependencies, or weights are errors, never a switch to the native MoT.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys

import torch
from torch import nn

from .model import _time_features, elapsed_for_actions


@contextmanager
def _local_model_environment(base_path):
    values = {"DIFFSYNTH_MODEL_BASE_PATH": str(base_path), "DIFFSYNTH_SKIP_DOWNLOAD": "true"}
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _load_components(cfg):
    if not cfg.wan_source_path:
        raise ValueError("backend='wan22' requires wan_source_path pointing to a local FastWAM checkout or its src directory")
    source = Path(cfg.wan_source_path).expanduser().resolve()
    if (source / "src" / "fastwam").is_dir():
        source = source / "src"
    if not (source / "fastwam").is_dir():
        raise FileNotFoundError(f"Official FastWAM package not found under {source}")
    base = Path(cfg.wan_model_base_path).expanduser().resolve()
    if not cfg.wan_model_base_path or not base.is_dir():
        raise FileNotFoundError("backend='wan22' requires wan_model_base_path with local Wan2.2 weights")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    try:
        from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
        from fastwam.models.wan22.wan_video_dit import WanVideoDiT
        from fastwam.models.wan22.action_dit import ActionDiT
        from fastwam.models.wan22.mot import MoT
    except ImportError as exc:
        raise ImportError(f"Official Wan backend dependency unavailable: {exc}. Install the dependencies of the selected FastWAM checkout; native is a separate explicit backend.") from exc
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if cfg.wan_dtype not in dtype_map:
        raise ValueError("wan_dtype must be float32, float16, or bfloat16")
    dtype = dtype_map[cfg.wan_dtype]
    video_cfg = dict(has_image_input=False, patch_size=(1, 2, 2), in_dim=48,
                     hidden_dim=3072, ffn_dim=14336, freq_dim=256, text_dim=4096,
                     out_dim=48, num_heads=24, attn_head_dim=128, num_layers=30,
                     eps=1e-6, seperated_timestep=True, require_clip_embedding=False,
                     require_vae_embedding=False, fuse_vae_embedding_in_latents=True,
                     use_gradient_checkpointing=True, video_attention_mask_mode="first_frame_causal",
                     action_conditioned=False, action_dim=4)
    action_cfg = dict(action_dim=4, hidden_dim=1024, ffn_dim=4096, num_heads=24,
                      attn_head_dim=128, num_layers=30, text_dim=4096, freq_dim=256,
                      eps=1e-6, use_gradient_checkpointing=True)
    with _local_model_environment(base):
        vconf, _, vaeconf, _ = _resolve_configs(model_id=cfg.wan_model_id,
                                               tokenizer_model_id=cfg.wan_tokenizer_model_id,
                                               redirect_common_files=True)
        # The upstream resolver uses this method to discover local paths.
        # skip_download=True is mandatory; no remote retrieval is authorized here.
        for item in (vaeconf, vconf) if cfg.wan_video_pretrained else (vaeconf,):
            item.skip_download = True
            item.download_if_necessary()
            paths = item.path if isinstance(item.path, list) else [item.path]
            if not paths or any(path is None or not Path(path).exists() for path in paths):
                raise FileNotFoundError(f"Local Wan weights missing for {cfg.wan_model_id} under {base}")
        vae = _load_registered_model(vaeconf.path, "wan_video_vae", torch_dtype=dtype, device="cpu")
        video = (_load_registered_model(vconf.path, "wan_video_dit", torch_dtype=dtype,
                                        device="cpu", model_kwargs_override=video_cfg)
                 if cfg.wan_video_pretrained else WanVideoDiT(**video_cfg).to(dtype=dtype))
        action = ActionDiT.from_pretrained(action_dit_config=action_cfg,
                                           action_dit_pretrained_path=cfg.wan_action_checkpoint or None,
                                           device="cpu", torch_dtype=dtype)
    return vae, video, action, MoT(mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=True)


class OfficialWanMoT(nn.Module):
    """48-channel causal Video VAE plus official 30-layer Video/Action MoT.

    Conditions are GT group tokens projected into the official context space;
    a language encoder is unnecessary. Components can be injected for adapter
    contract tests; production construction always uses the explicit loader.
    """

    def __init__(self, cfg, components=None):
        super().__init__()
        if cfg.horizon % 4 or cfg.image_size % 32:
            raise ValueError("Wan2.2 requires horizon divisible by 4 and image_size divisible by 32")
        self.cfg = cfg
        self.vae, self.video_expert, self.action_expert, self.mot = components or _load_components(cfg)
        self.vae.requires_grad_(False).eval()
        if cfg.freeze_video_backbone:
            self.video_expert.requires_grad_(False)
        # Infer dimensions from modules, enabling small contract-test fixtures.
        context_width = self.video_expert.text_embedding[0].in_features
        dtype = next(self.video_expert.parameters()).dtype
        self.condition_projection = nn.Linear(cfg.hidden_dim, context_width).to(dtype=dtype)
        self.action_time = nn.Linear(7, self.action_expert.hidden_dim).to(dtype=dtype)

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        return self

    @torch.no_grad()
    def encode_video(self, rgb):
        dtype = next(self.vae.parameters()).dtype
        values = (rgb.to(dtype=dtype) * 2 - 1).clamp(-1, 1)
        latent = self.vae.encode([sample.permute(1, 0, 2, 3).contiguous() for sample in values], device=rgb.device, tiled=False)
        return latent.permute(0, 2, 1, 3, 4).contiguous()  # [B,F,C,H,W]

    def video_validity(self, action_valid):
        return action_valid.reshape(action_valid.size(0), -1, 4).all(dim=-1)

    def forward(self, video, action, conditions, condition_valid, t_video, t_action, future_dt):
        dtype = next(self.video_expert.parameters()).dtype
        context = self.condition_projection(conditions.to(dtype=dtype))
        vp = self.video_expert.pre_dit(x=video.permute(0, 2, 1, 3, 4).to(dtype=dtype),
                                      timestep=t_video.to(dtype=dtype) * 1000,
                                      context=context, context_mask=condition_valid,
                                      fuse_vae_embedding_in_latents=True)
        ap = self.action_expert.pre_dit(action_tokens=action.to(dtype=dtype),
                                       timestep=t_action.to(dtype=dtype) * 1000,
                                       context=context, context_mask=condition_valid)
        ap["tokens"] = ap["tokens"] + self.action_time(_time_features(elapsed_for_actions(future_dt)).to(dtype=dtype))
        vl, al = vp["tokens"].size(1), ap["tokens"].size(1)
        first = vp["meta"]["tokens_per_frame"]
        mask = torch.zeros(vl + al, vl + al, dtype=torch.bool, device=video.device)
        mask[:vl, :vl] = self.video_expert.build_video_to_video_mask(vl, first, video.device)
        # Future video may consume action tokens, current video must not.
        mask[first:vl, vl:] = True
        mask[vl:, :first] = True
        mask[vl:, vl:] = True
        out = self.mot(embeds_all={"video": vp["tokens"], "action": ap["tokens"]},
                       attention_mask=mask, freqs_all={"video": vp["freqs"], "action": ap["freqs"]},
                       context_all={name: {"context": pre["context"], "mask": pre["context_mask"]}
                                    for name, pre in (("video", vp), ("action", ap))},
                       t_mod_all={"video": vp["t_mod"], "action": ap["t_mod"]})
        video_flow = self.video_expert.post_dit(out["video"], vp).permute(0, 2, 1, 3, 4)
        action_flow = self.action_expert.post_dit(out["action"], ap)
        return video_flow.float(), action_flow.float()
