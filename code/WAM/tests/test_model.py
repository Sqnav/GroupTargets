"""CPU contract tests for GT conditioning, flow training, and causal masking."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from WAM.src.model import GroupWAM, ModelConfig


class _TinyVAE(nn.Module):
    """API fixture for WanVideoVAE38's list-of-videos wrapper, not its model."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.frame_counts = []

    def encode(self, videos, device, tiled=False):
        assert isinstance(videos, list) and not tiled
        result = []
        for video in videos:
            assert video.ndim == 4 and video.size(0) == 3  # C,F,H,W
            assert video.device == device and video.min() >= -1 and video.max() <= 1
            self.frame_counts.append(video.size(1))
            # Causal first latent; one representative for each later 4-frame block.
            frames = F.adaptive_avg_pool2d(video[:, ::4].permute(1, 0, 2, 3), (2, 2))
            result.append(frames.permute(1, 0, 2, 3))
        return torch.stack(result)  # B,C,F_lat,H_lat,W_lat


class _TinyOfficialBlock(nn.Module):
    def __init__(self, width, attention_dim=16):
        super().__init__()
        self.qkv = nn.Linear(width, attention_dim * 3)
        self.out = nn.Linear(attention_dim, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())


class _TinyVideoExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 24
        self.text_embedding = nn.Sequential(nn.Linear(16, 24))
        self.encoder = nn.Linear(3, 24)
        self.head = nn.Linear(24, 3)
        self.time = nn.Linear(1, 24)
        self.blocks = nn.ModuleList([_TinyOfficialBlock(24) for _ in range(2)])

    def pre_dit(self, x, timestep, context, context_mask=None, action=None,
                fuse_vae_embedding_in_latents=False, control_camera_latents_input=None):
        assert x.ndim == 5 and fuse_vae_embedding_in_latents and action is None
        b, c, frames, height, width = x.shape
        assert c == 3 and context_mask.shape == context.shape[:2]
        tokens = self.encoder(x.permute(0, 2, 3, 4, 1).reshape(b, -1, c))
        times = timestep[:, None, None].expand(b, frames, height * width).clone()
        times[:, 0] = 0
        times = self.time(times.flatten(1)[..., None] / 1000)
        tokens = tokens + times
        return {"tokens": tokens, "freqs": tokens.new_zeros(tokens.size(1), 1, 2),
                "t": times, "t_mod": times[:, :, None].expand(-1, -1, 6, -1),
                "context": self.text_embedding(context),
                "context_mask": context_mask[:, None].expand(-1, tokens.size(1), -1),
                "meta": {"grid_size": (frames, height, width), "tokens_per_frame": height * width, "batch_size": b}}

    def build_video_to_video_mask(self, video_seq_len, video_tokens_per_frame, device):
        allowed = torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)
        allowed[:video_tokens_per_frame, video_tokens_per_frame:] = False
        return allowed

    def post_dit(self, x_tokens, pre_state):
        frames, height, width = pre_state["meta"]["grid_size"]
        return self.head(x_tokens).reshape(x_tokens.size(0), frames, height, width, 3).permute(0, 4, 1, 2, 3)


class _TinyActionExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 16
        self.encoder = nn.Linear(4, 16)
        self.text_embedding = nn.Linear(16, 16)
        self.time = nn.Linear(1, 16)
        self.head = nn.Linear(16, 4)
        self.blocks = nn.ModuleList([_TinyOfficialBlock(16) for _ in range(2)])

    def pre_dit(self, action_tokens, timestep, context, context_mask=None):
        b, horizon, _ = action_tokens.shape
        time = self.time(timestep[:, None] / 1000)
        tokens = self.encoder(action_tokens) + time[:, None]
        return {"tokens": tokens, "freqs": tokens.new_zeros(horizon, 1, 2),
                "t": time, "t_mod": time[:, None].expand(-1, 6, -1),
                "context": self.text_embedding(context),
                "context_mask": context_mask[:, None].expand(-1, horizon, -1),
                "meta": {"batch_size": b, "seq_len": horizon}}

    def post_dit(self, tokens, pre_state):
        assert tokens.shape[:2] == (pre_state["meta"]["batch_size"], pre_state["meta"]["seq_len"])
        return self.head(tokens)


class _TinyOfficialMoT(nn.Module):
    """Strict official forward signature with two-layer actual masked attention."""

    def __init__(self, video, action):
        super().__init__()
        self.mixtures = nn.ModuleDict({"video": video, "action": action})
        self.calls = []

    def forward(self, embeds_all, attention_mask, freqs_all, context_all, t_mod_all):
        assert set(embeds_all) == set(freqs_all) == set(context_all) == set(t_mod_all) == {"video", "action"}
        vl = embeds_all["video"].size(1)
        al = embeds_all["action"].size(1)
        assert attention_mask.shape == (vl + al, vl + al)
        self.calls.append((vl, attention_mask.detach().clone()))
        tokens = dict(embeds_all)
        for layer in range(2):
            projections = [self.mixtures[name].blocks[layer].qkv(tokens[name]).chunk(3, dim=-1) for name in ("video", "action")]
            q, k, v = [torch.cat([parts[index] for parts in projections], dim=1)[:, None] for index in range(3)]
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)[..., 0, :, :]
            for name, attended in (("video", mixed[:, :vl]), ("action", mixed[:, vl:])):
                pre = context_all[name]
                assert set(pre) == {"context", "mask"}
                assert pre["mask"].shape == (tokens[name].size(0), tokens[name].size(1), pre["context"].size(1))
                valid = pre["mask"].to(tokens[name])
                context = torch.einsum("bsc,bcd->bsd", valid, pre["context"]) / valid.sum(-1, keepdim=True).clamp_min(1)
                block = self.mixtures[name].blocks[layer]
                updated = tokens[name] + block.out(attended) + context
                tokens[name] = updated + block.ffn(updated)
        return tokens


def tiny_official_components():
    vae, video, action = _TinyVAE(), _TinyVideoExpert(), _TinyActionExpert()
    return vae, video, action, _TinyOfficialMoT(video, action)


def example_batch(batch_size=2, history=3, members=4, horizon=4, size=16):
    b, t, n, h = batch_size, history, members, horizon
    eye = torch.eye(3).expand(b, t, 3, 3).clone()
    inputs = {
        "position": torch.randn(b, t, n, 3) * 10,
        "velocity": torch.randn(b, t, n, 3),
        "member_valid": torch.ones(b, t, n, dtype=torch.bool),
        "velocity_valid": torch.ones(b, t, n, dtype=torch.bool),
        "boxes": torch.rand(b, t, n, 4),
        "box_valid": torch.ones(b, t, n, dtype=torch.bool),
        "visibility": torch.ones(b, t, n),
        "history_valid": torch.ones(b, t, dtype=torch.bool),
        "observer_position": torch.randn(b, t, 3),
        "observer_rotation": eye,
        "camera_position": torch.randn(b, t, 3),
        "camera_rotation": eye.clone(),
        "previous_action": torch.randn(b, t, 4),
        "previous_action_valid": torch.ones(b, t, dtype=torch.bool),
        "history_time": torch.arange(t, dtype=torch.float32).expand(b, t),
        "future_dt": torch.ones(b, h) * 0.5,
        "intrinsics": torch.tensor([320., 320., 320., 320.]).expand(b, 4),
        "image_size": torch.tensor([640., 640.]).expand(b, 2),
        "rgb_current": torch.rand(b, 3, size, size),
    }
    labels = {"actions": torch.randn(b, h, 4), "action_valid": torch.ones(b, h, dtype=torch.bool),
              "rgb_future": torch.rand(b, h, 3, size, size),
              "future_position": torch.randn(b, h, n, 3), "future_valid": torch.ones(b, h, n, dtype=torch.bool)}
    return {"inputs": inputs, "labels": labels}


class ModelContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.cfg = ModelConfig(horizon=4, image_size=16, history_frames=3, hidden_dim=32,
                               video_hidden_dim=24, layers=2, heads=4, patch_size=8)
        self.model = GroupWAM(self.cfg)
        self.batch = example_batch()

    def sample(self, inputs):
        return self.model.sample_actions(inputs, candidate_count=3, steps=2, generator=torch.Generator().manual_seed(13))

    def test_sample_shape_and_member_permutation_invariance(self):
        before = self.sample(self.batch["inputs"])
        changed = copy.deepcopy(self.batch["inputs"])
        for key in ("position", "velocity", "member_valid", "velocity_valid", "boxes", "box_valid", "visibility"):
            changed[key] = changed[key][:, :, [3, 1, 0, 2]]
        after = self.sample(changed)
        self.assertEqual(tuple(before.shape), (2, 3, 4, 4))
        torch.testing.assert_close(before, after, atol=2e-5, rtol=2e-5)

    def test_future_video_cannot_change_action_flow_even_indirectly(self):
        inputs = self.batch["inputs"]
        clean = self.model.experts.encode_video(torch.cat([inputs["rgb_current"][:, None], self.batch["labels"]["rgb_future"]], dim=1))
        changed = clean.clone()
        changed[:, 1:] = torch.randn_like(changed[:, 1:]) * 100
        action = torch.randn(2, 4, 4)
        tv = torch.tensor([0.2, 0.7])
        ta = torch.tensor([0.8, 0.3])
        v1, a1 = self.model(inputs, clean, action, tv, ta)
        v2, a2 = self.model(inputs, changed, action, tv, ta)
        torch.testing.assert_close(a1, a2, atol=0, rtol=0)
        torch.testing.assert_close(v1[:, 0], v2[:, 0], atol=0, rtol=0)
        self.assertGreater((v1[:, 1:] - v2[:, 1:]).abs().max().item(), 1e-3)
        _, a3 = self.model(inputs, clean[:, :1], action, torch.zeros_like(tv), ta)
        torch.testing.assert_close(a1, a3, atol=2e-6, rtol=2e-6)

    def test_labels_never_enter_inference_conditions(self):
        before = self.sample(self.batch["inputs"])
        for key in self.batch["labels"]:
            self.batch["labels"][key] = torch.randn_like(self.batch["labels"][key].float()) * 1000
        after = self.sample(self.batch["inputs"])
        torch.testing.assert_close(before, after, atol=0, rtol=0)

    def test_joint_flow_backward_updates_both_experts(self):
        result = self.model.loss(self.batch)
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertEqual(tuple(result["per_sample_loss"].shape), (2,))
        result["loss"].backward()
        for branch in (self.model.experts.video_head, self.model.experts.action_head,
                       self.model.experts.layers[0].video, self.model.experts.layers[0].action,
                       self.model.condition_encoder.member_encoder):
            amount = sum(p.grad.abs().sum().item() for p in branch.parameters() if p.grad is not None)
            self.assertGreater(amount, 0)

    def test_all_missing_members_and_history_remain_finite(self):
        inputs = self.batch["inputs"]
        for key in ("member_valid", "velocity_valid", "box_valid", "history_valid", "previous_action_valid"):
            inputs[key].zero_()
        inputs["position"].fill_(float("nan"))
        inputs["velocity"].fill_(float("nan"))
        self.assertTrue(torch.isfinite(self.sample(inputs)).all())
        self.batch["labels"]["action_valid"].zero_()
        result = self.model.loss(self.batch)
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertEqual(result["loss"].item(), 0.)

    def test_translation_of_world_origin_does_not_change_actions(self):
        inputs = copy.deepcopy(self.batch["inputs"])
        before = self.sample(inputs)
        shift = torch.tensor([100., -200., 50.])
        for key in ("position", "observer_position", "camera_position"):
            inputs[key] += shift
        after = self.sample(inputs)
        torch.testing.assert_close(before, after, atol=2e-5, rtol=2e-5)

    def test_official_backend_never_silently_falls_back(self):
        cfg = ModelConfig(backend="wan22", image_size=64, horizon=8)
        with self.assertRaisesRegex(ValueError, "wan_source_path"):
            GroupWAM(cfg)


class OfficialWanAdapterContractTests(unittest.TestCase):
    """Exercise the adapter with API-compatible tiny components, no Wan weights."""

    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.components = tiny_official_components()
        cfg = ModelConfig(backend="wan22", horizon=8, image_size=64,
                          hidden_dim=16, video_hidden_dim=24, heads=4, layers=2)
        with mock.patch("WAM.src.wan._load_components", return_value=self.components):
            self.model = GroupWAM(cfg)
        self.batch = example_batch(horizon=8, size=64)

    def test_loss_backward_uses_wrapper_latent_layout_and_both_experts(self):
        vae, video, action, mot = self.components
        self.model.train()
        self.assertFalse(vae.training)
        loss = self.model.loss(self.batch)
        self.assertTrue(torch.isfinite(loss["loss"]))
        self.assertEqual(tuple(loss["per_sample_video_loss"].shape), (2,))
        self.assertEqual(vae.frame_counts, [9, 9])
        self.assertEqual(mot.calls[-1][0], 12)  # 3 latent frames × 4 patches
        loss["loss"].backward()
        self.assertIsNone(vae.anchor.grad)
        for module in (video, action, self.model.experts.condition_projection, self.model.condition_encoder):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None), 0)
        expected = torch.tensor([[True, False], [False, True]])
        flags = torch.ones(2, 8, dtype=torch.bool)
        flags[0, 5] = False
        flags[1, 0] = False
        torch.testing.assert_close(self.model.experts.video_validity(flags), expected)

    def test_future_latents_cannot_reach_current_or_action_across_layers(self):
        inputs = self.batch["inputs"]
        adapter = self.model.experts
        rgb = torch.cat([inputs["rgb_current"][:, None], self.batch["labels"]["rgb_future"]], dim=1)
        video = adapter.encode_video(rgb)
        self.assertEqual(tuple(video.shape), (2, 3, 3, 2, 2))
        current = adapter.encode_video(inputs["rgb_current"][:, None])
        torch.testing.assert_close(video[:, :1], current, atol=0, rtol=0)
        changed = video.clone()
        changed[:, 1:] += torch.randn_like(changed[:, 1:]) * 100
        actions = torch.randn(2, 8, 4)
        tv, ta = torch.tensor([0.4, 0.7]), torch.tensor([0.6, 0.8])
        v1, a1 = self.model(inputs, video, actions, tv, ta)
        v2, a2 = self.model(inputs, changed, actions, tv, ta)
        torch.testing.assert_close(a1, a2, atol=0, rtol=0)
        torch.testing.assert_close(v1[:, :1], v2[:, :1], atol=0, rtol=0)
        self.assertGreater((v1[:, 1:] - v2[:, 1:]).abs().max().item(), 1e-3)
        _, a_current = self.model(inputs, current, actions, torch.zeros_like(tv), ta)
        torch.testing.assert_close(a1, a_current, atol=2e-6, rtol=2e-6)
        vl, mask = self.components[-1].calls[0]
        first = 4
        self.assertFalse(mask[:first, first:].any())
        self.assertFalse(mask[vl:, first:vl].any())
        self.assertTrue(mask[first:vl, vl:].all())

    def test_sampling_passes_only_current_frame_and_returns_physical_candidates(self):
        vae, _, _, mot = self.components
        self.model.eval()
        with torch.no_grad():
            sample = self.model.sample_actions(self.batch["inputs"], candidate_count=3, steps=3,
                                               generator=torch.Generator().manual_seed(17))
        self.assertEqual(tuple(sample.shape), (2, 3, 8, 4))
        self.assertTrue(torch.isfinite(sample).all())
        self.assertEqual(vae.frame_counts, [1, 1])
        self.assertEqual([vl for vl, _ in mot.calls], [4, 4, 4])


if __name__ == "__main__":
    unittest.main()
