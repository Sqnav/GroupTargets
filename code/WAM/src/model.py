"""GT group conditioned video/action flow model.

``native`` is a small, trainable RGB-patch MoT, not a Wan pretrained model.
Only past/current GT fields in ``inputs`` form conditions. Labels never enter
that encoder. All rotations map local coordinates into world NED; intrinsics
are [fx, fy, cx, cy] and image_size is [width, height]. Actions are per-step
source-body displacement in metres and yaw increments in degrees.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    horizon: int = 8
    image_size: int = 64
    history_frames: int = 10
    hidden_dim: int = 256
    video_hidden_dim: int = 256
    layers: int = 4
    heads: int = 8
    patch_size: int = 8
    action_scale_m: float = 5.0
    yaw_scale_deg: float = 10.0
    position_scale_m: float = 50.0
    velocity_scale_mps: float = 10.0
    lambda_video: float = 1.0
    backend: str = "native"
    wan_source_path: str = ""
    wan_model_base_path: str = ""
    wan_model_id: str = "Wan-AI/Wan2.2-TI2V-5B"
    wan_tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"
    wan_dtype: str = "bfloat16"
    wan_video_pretrained: bool = True
    wan_action_checkpoint: str = ""
    freeze_video_backbone: bool = False

    def __post_init__(self):
        for key in ("horizon", "image_size", "history_frames", "hidden_dim", "video_hidden_dim", "layers", "heads", "patch_size"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if min(self.action_scale_m, self.yaw_scale_deg, self.position_scale_m, self.velocity_scale_mps) <= 0:
            raise ValueError("normalization scales must be positive")
        if self.lambda_video < 0:
            raise ValueError("lambda_video must be nonnegative")
        if self.backend not in ("native", "wan22"):
            raise ValueError("backend must be 'native' or 'wan22'; no fallback is performed")


def _finite(value: Tensor) -> Tensor:
    return torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)


def _time_features(time: Tensor) -> Tensor:
    frequencies = time.new_tensor([0.1, 1.0, 10.0])
    phase = time[..., None] * frequencies
    return torch.cat([time[..., None], phase.sin(), phase.cos()], dim=-1)


class GroupConditionEncoder(nn.Module):
    """Shared member encoder and masked set mean; independent of member order."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.member_encoder = nn.Sequential(nn.Linear(17, d), nn.SiLU(), nn.Linear(d, d))
        self.nav_encoder = nn.Sequential(nn.Linear(29, d), nn.SiLU(), nn.Linear(d, d))
        self.time_encoder = nn.Linear(7, d)
        self.count_encoder = nn.Linear(1, d)
        self.camera_encoder = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.null_token = nn.Parameter(torch.zeros(1, 1, d))

    def forward(self, inputs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        p = _finite(inputs["position"])
        if p.ndim != 4 or p.size(-1) != 3:
            raise ValueError("position must be [B,T,N,3]")
        b, t, n, _ = p.shape
        history_valid = inputs["history_valid"].bool()
        valid = inputs["member_valid"].bool() & history_valid[..., None]
        op = _finite(inputs["observer_position"])
        orot = _finite(inputs["observer_rotation"])
        cp = _finite(inputs["camera_position"])
        crot = _finite(inputs["camera_rotation"])
        # Origins and frames are fixed to current observation, not future GT.
        body_inv = orot[:, -1].transpose(-1, -2)
        optical_inv = crot[:, -1].transpose(-1, -2)
        rel_body = torch.einsum("bij,btnj->btni", body_inv, p - op[:, -1, None, None]) / cfg.position_scale_m
        rel_camera = torch.einsum("bij,btnj->btni", optical_inv, p - cp[:, -1, None, None]) / cfg.position_scale_m
        vv = inputs["velocity_valid"].bool() & valid
        velocity = torch.einsum("bij,btnj->btni", body_inv, _finite(inputs["velocity"])) / cfg.velocity_scale_mps
        velocity = velocity * vv[..., None]
        bv = inputs["box_valid"].bool() & valid
        boxes = _finite(inputs["boxes"]) * bv[..., None]
        visibility = _finite(inputs["visibility"]) * valid
        feature = torch.cat([rel_body, rel_camera, velocity, boxes,
                             valid[..., None], vv[..., None], bv[..., None], visibility[..., None]], dim=-1)
        feature = feature * valid[..., None]
        encoded = self.member_encoder(feature) * valid[..., None]
        count = valid.sum(dim=2, keepdim=True)
        group = encoded.sum(dim=2) / count.clamp_min(1)
        group = group + self.count_encoder(count.float().log1p())
        op_rel = torch.einsum("bij,btj->bti", body_inv, op - op[:, -1:]) / cfg.position_scale_m
        cp_rel = torch.einsum("bij,btj->bti", body_inv, cp - op[:, -1:]) / cfg.position_scale_m
        orot_rel = torch.einsum("bij,btjk->btik", body_inv, orot).flatten(-2)
        crot_rel = torch.einsum("bij,btjk->btik", body_inv, crot).flatten(-2)
        previous_valid = inputs["previous_action_valid"].bool() & history_valid
        scale = p.new_tensor([cfg.action_scale_m] * 3 + [cfg.yaw_scale_deg])
        previous = _finite(inputs["previous_action"]) / scale
        previous = previous * previous_valid[..., None]
        nav = torch.cat([op_rel, orot_rel, cp_rel, crot_rel, previous, previous_valid[..., None]], dim=-1)
        time = _finite(inputs["history_time"])
        time = time - time[:, -1:]
        navigation = self.nav_encoder(nav)
        temporal = self.time_encoder(_time_features(time))
        tokens = self.norm(group + navigation + temporal)
        tokens = tokens * history_valid[..., None]
        # Preserve individual members as an unordered set, in addition to the
        # frame-wise group summary. The same member index denotes a stable ID
        # across the history. Pool its valid trajectory without collapsing
        # different members into one centroid token.
        contextual_members = encoded + navigation[:, :, None] + temporal[:, :, None]
        current_members = self.norm(contextual_members[:, -1]) * valid[:, -1, :, None]
        trajectory_count = valid.sum(dim=1).clamp_min(1)[..., None]
        trajectories = (contextual_members * valid[..., None]).sum(dim=1) / trajectory_count
        trajectory_valid = valid.any(dim=1)
        trajectories = self.norm(trajectories) * trajectory_valid[..., None]
        sizes = _finite(inputs["image_size"]).clamp_min(1)
        intrinsics = _finite(inputs["intrinsics"]) / sizes[:, [0, 1, 0, 1]]
        camera = self.camera_encoder(intrinsics)[:, None]
        # A null token and camera token always remain valid, even all-missing GT.
        tokens = torch.cat([tokens, current_members, trajectories, camera, self.null_token.expand(b, -1, -1)], dim=1)
        mask = torch.cat([history_valid, valid[:, -1], trajectory_valid,
                          torch.ones(b, 2, dtype=torch.bool, device=p.device)], dim=1)
        return tokens, mask


class _ExpertBlock(nn.Module):
    def __init__(self, width: int, attention_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, attention_dim * 3)
        self.out = nn.Linear(attention_dim, width)
        self.time = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def attention_input(self, x: Tensor, time: Tensor):
        shift, scale = self.time(_time_features(time)).chunk(2, dim=-1)
        return self.qkv(self.norm(x) * (1 + scale) + shift).chunk(3, dim=-1)

    def finish(self, x: Tensor, attended: Tensor):
        x = x + self.out(attended)
        return x + self.ffn(x)


class _MoTLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.video = _ExpertBlock(cfg.video_hidden_dim, cfg.hidden_dim)
        self.action = _ExpertBlock(cfg.hidden_dim, cfg.hidden_dim)
        self.condition_kv = nn.Linear(cfg.hidden_dim, 2 * cfg.hidden_dim)

    def forward(self, video, action, conditions, condition_valid, video_time, action_time, current_tokens):
        vq, vk, vv = self.video.attention_input(video, video_time)
        aq, ak, av = self.action.attention_input(action, action_time)
        ck, cv = self.condition_kv(conditions).chunk(2, dim=-1)
        q = torch.cat([vq, aq], dim=1)
        k = torch.cat([vk, ak, ck], dim=1)
        value = torch.cat([vv, av, cv], dim=1)
        b, vl, d = video.shape[0], video.shape[1], aq.shape[-1]
        al, cl = action.shape[1], conditions.shape[1]
        allowed = torch.ones(b, vl + al, vl + al + cl, dtype=torch.bool, device=video.device)
        # Current video cannot consume future video or actions, at any layer.
        allowed[:, :current_tokens, current_tokens:vl + al] = False
        # Action only reads current video; future observations cannot reach it.
        allowed[:, vl:, current_tokens:vl] = False
        allowed[:, :, vl + al:] = condition_valid[:, None]
        def heads(x):
            return x.reshape(b, -1, self.heads, d // self.heads).transpose(1, 2)
        attended = F.scaled_dot_product_attention(heads(q), heads(k), heads(value), attn_mask=allowed[:, None])
        attended = attended.transpose(1, 2).reshape(b, vl + al, d)
        return self.video.finish(video, attended[:, :vl]), self.action.finish(action, attended[:, vl:])


class NativeMoT(nn.Module):
    """Two independent experts with projected QKV and shared attention per layer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        pixels = cfg.patch_size ** 2 * 3
        patches = (cfg.image_size // cfg.patch_size) ** 2
        self.video_encoder = nn.Linear(pixels, cfg.video_hidden_dim)
        self.video_spatial = nn.Parameter(torch.randn(1, patches, cfg.video_hidden_dim) * 0.02)
        self.video_temporal = nn.Linear(7, cfg.video_hidden_dim)
        self.action_encoder = nn.Linear(4, cfg.hidden_dim)
        self.action_temporal = nn.Linear(7, cfg.hidden_dim)
        self.action_position = nn.Parameter(torch.randn(1, cfg.horizon, cfg.hidden_dim) * 0.02)
        self.layers = nn.ModuleList([_MoTLayer(cfg) for _ in range(cfg.layers)])
        self.video_head = nn.Sequential(nn.LayerNorm(cfg.video_hidden_dim), nn.Linear(cfg.video_hidden_dim, pixels))
        self.action_head = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, 4))

    def encode_video(self, rgb: Tensor) -> Tensor:
        b, f, c, h, w = rgb.shape
        if (c, h, w) != (3, self.cfg.image_size, self.cfg.image_size):
            raise ValueError("RGB size must match ModelConfig.image_size")
        return F.unfold(rgb.reshape(b * f, c, h, w), self.cfg.patch_size, stride=self.cfg.patch_size).transpose(1, 2).reshape(b, f, -1, 3 * self.cfg.patch_size ** 2)

    def video_validity(self, action_valid: Tensor) -> Tensor:
        return action_valid

    def forward(self, video: Tensor, action: Tensor, conditions: Tensor, condition_valid: Tensor,
                t_video: Tensor, t_action: Tensor, future_dt: Tensor):
        # video is [B,F,P,Dpixel]; F=1 at inference, H+1 during training.
        b, frames, patches, _ = video.shape
        elapsed = F.pad(future_dt.cumsum(dim=1), (1, 0))[:, :frames]
        v = self.video_encoder(video) + self.video_spatial[:, None] + self.video_temporal(_time_features(elapsed))[:, :, None]
        v = v.flatten(1, 2)
        a = self.action_encoder(action) + self.action_position + self.action_temporal(_time_features(elapsed_for_actions(future_dt)))
        vt = t_video[:, None, None].expand(b, frames, patches).clone()
        vt[:, 0] = 0  # Current video modulation cannot depend on future noise.
        vt = vt.flatten(1, 2)
        at = t_action[:, None].expand(b, action.shape[1])
        for layer in self.layers:
            v, a = layer(v, a, conditions, condition_valid, vt, at, patches)
        return self.video_head(v).reshape_as(video), self.action_head(a)


def elapsed_for_actions(future_dt: Tensor) -> Tensor:
    """Source time of each transition a_t, starting at current time zero."""
    return F.pad(future_dt.cumsum(dim=1), (1, 0))[:, :-1]


class GroupWAM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.condition_encoder = GroupConditionEncoder(config)
        if config.backend == "native":
            self.experts = NativeMoT(config)
        else:
            from .wan import OfficialWanMoT
            self.experts = OfficialWanMoT(config)
        self.register_buffer("action_scale", torch.tensor([config.action_scale_m] * 3 + [config.yaw_scale_deg]))

    def normalize_actions(self, actions: Tensor) -> Tensor:
        return actions / self.action_scale

    def forward(self, inputs, noisy_video, noisy_actions, t_video, t_action):
        conditions, valid = self.condition_encoder(inputs)
        return self.experts(noisy_video, noisy_actions, conditions, valid, t_video, t_action, _finite(inputs["future_dt"]))

    def loss(self, batch: Mapping[str, Mapping[str, Tensor]]) -> dict[str, Tensor]:
        inputs, labels = batch["inputs"], batch["labels"]
        actions = self.normalize_actions(_finite(labels["actions"]))
        b, h, a = actions.shape
        if (h, a) != (self.config.horizon, 4):
            raise ValueError("actions must be [B,config.horizon,4]")
        rgb = torch.cat([_finite(inputs["rgb_current"])[:, None], _finite(labels["rgb_future"])], dim=1)
        clean_video = self.experts.encode_video(rgb)
        noise_video = torch.randn_like(clean_video)
        noise_action = torch.randn_like(actions)
        # Draw noise before using future labels in the network; reproducible
        # perturbation tests can hold the random state fixed.
        t_video = torch.rand(b, device=actions.device)
        t_action = torch.rand(b, device=actions.device)
        tv = t_video.reshape(b, *([1] * (clean_video.ndim - 1)))
        noisy_video = (1 - tv) * clean_video + tv * noise_video
        # Both native and official encoded video use time dimension 1.
        noisy_video[:, 0] = clean_video[:, 0]
        noisy_actions = (1 - t_action[:, None, None]) * actions + t_action[:, None, None] * noise_action
        video_flow, action_flow = self.forward(inputs, noisy_video, noisy_actions, t_video, t_action)
        action_valid = labels["action_valid"].bool()
        am = action_valid[..., None].to(action_flow)
        per_action = ((action_flow - (noise_action - actions)).square() * am).sum(dim=(1, 2)) / (am.sum(dim=(1, 2)) * 4).clamp_min(1)
        video_valid = self.experts.video_validity(action_valid)
        vm = video_valid.reshape(b, video_valid.size(1), *([1] * (video_flow.ndim - 2))).to(video_flow)
        video_error = (video_flow[:, 1:] - (noise_video - clean_video)[:, 1:]).square()
        dims = tuple(range(1, video_error.ndim))
        per_video = (video_error * vm).sum(dim=dims) / vm.expand_as(video_error).sum(dim=dims).clamp_min(1)
        per_total = per_action + self.config.lambda_video * per_video
        return {"loss": per_total.mean(), "action_loss": per_action.mean(), "video_loss": per_video.mean(),
                "per_sample_loss": per_total, "per_sample_action_loss": per_action, "per_sample_video_loss": per_video}

    @torch.no_grad()
    def sample_actions(self, inputs: Mapping[str, Tensor], candidate_count: int = 4, steps: int = 10,
                       generator: torch.Generator | None = None) -> Tensor:
        if candidate_count < 1 or steps < 1:
            raise ValueError("candidate_count and steps must be positive")
        conditions, valid = self.condition_encoder(inputs)
        b, k, h = conditions.size(0), candidate_count, self.config.horizon
        video = self.experts.encode_video(_finite(inputs["rgb_current"])[:, None])
        video = video.repeat_interleave(k, dim=0)
        conditions = conditions.repeat_interleave(k, dim=0)
        valid = valid.repeat_interleave(k, dim=0)
        dt = _finite(inputs["future_dt"]).repeat_interleave(k, dim=0)
        action = torch.randn(b * k, h, 4, device=conditions.device, dtype=conditions.dtype, generator=generator)
        for index in range(steps):
            t = action.new_full((b * k,), 1 - index / steps)
            _, flow = self.experts(video, action, conditions, valid, torch.zeros_like(t), t, dt)
            action = action - flow / steps
        return (action * self.action_scale).reshape(b, k, h, 4)
