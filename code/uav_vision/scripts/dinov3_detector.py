"""RGB-only DINOv3 + FPN + Faster R-CNN. No DEIM detection head is used.

The vendored Meta backbone is loaded directly, without importing DEIM's engine.
Initialization uses ONLY the DINOv3 tensors from the pinned public COCO model,
never the former UAV detector checkpoint. This is COCO-adapted initialization,
not a claim to use untouched LVD-1689M weights.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign
from ..layout import DETECTION_RESULTS, result_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = DETECTION_RESULTS / "training/dinov3_fpn_uav/best.pt"
INITIAL = ROOT.parents[1] / "weights/uav_detection/models/deimv2_l_coco/model.safetensors"
INITIAL_SHA = "c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163"
ARCHITECTURE = "dinov3_vits16_fpn_fasterrcnn_v1"


def sha256(path):
    h = hashlib.sha256()
    with result_path(path).open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def backbone_class():
    name = "rvwm_vendor_dinov3"
    if name not in sys.modules:
        path = ROOT / "third_party/dinov3/__init__.py"
        spec = importlib.util.spec_from_file_location(name, path,
                submodule_search_locations=[str(path.parent)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].DinoVisionTransformer


class DINOFeaturePyramid(nn.Module):
    out_channels = 192

    def __init__(self, initialize=True):
        super().__init__()
        self.dino = backbone_class()(name="dinov3_vits16")
        if initialize:
            if not INITIAL.is_file() or sha256(INITIAL) != INITIAL_SHA:
                raise ValueError("Missing/changed pinned DINOv3 initialization; no random fallback")
            from safetensors import safe_open
            prefix = "backbone.dinov3."
            with safe_open(str(INITIAL), framework="pt") as f:
                state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
            self.dino.load_state_dict(state, strict=True)
        # Fine-tune blocks 8..11 and output normalization; preserve early features.
        self.dino.requires_grad_(False)
        for block in self.dino.blocks[8:]:
            block.requires_grad_(True)
        self.dino.norm.requires_grad_(True)
        self.projections = nn.ModuleList([nn.Conv2d(384, 192, 1) for _ in range(4)])
        # Genuine stride-4 image detail supplements upsampled patch tokens.
        self.detail = nn.Sequential(nn.Conv2d(3, 48, 3, 2, 1), nn.GroupNorm(8, 48),
                nn.GELU(), nn.Conv2d(48, 192, 3, 2, 1), nn.GroupNorm(16, 192), nn.GELU())
        self.fpn = FeaturePyramidNetwork([192] * 4, 192)

    def forward(self, x):
        features = self.dino.get_intermediate_layers(x, n=[2, 5, 8, 11], reshape=True)
        maps = OrderedDict()
        for i, (feature, project, stride) in enumerate(zip(features, self.projections, [4, 8, 16, 32])):
            value = F.interpolate(project(feature), size=(x.shape[-2] // stride, x.shape[-1] // stride),
                                  mode="bilinear", align_corners=False)
            if i == 0:
                value = value + self.detail(x)
            maps[str(i)] = value
        return self.fpn(maps)


def build_model(config, initialize=True):
    return FasterRCNN(DINOFeaturePyramid(initialize), num_classes=2,
        min_size=config.get("min_size", 720), max_size=config.get("max_size", 1280),
        rpn_anchor_generator=AnchorGenerator(((8, 16, 32), (32, 64, 96), (96, 128, 192), (192, 256, 384)),
                                            ((0.25, 0.5, 1., 2., 4.),) * 4),
        box_roi_pool=MultiScaleRoIAlign(["0", "1", "2", "3"], 7, 2),
        rpn_pre_nms_top_n_train=2000, rpn_post_nms_top_n_train=1000,
        rpn_pre_nms_top_n_test=1500, rpn_post_nms_top_n_test=500,
        box_detections_per_img=100, box_score_thresh=0.001, box_nms_thresh=0.5)


class DINOv3Detector:
    """Load an explicitly trained checkpoint; detect() accepts only RGB uint8."""
    def __init__(self, weights, device="cuda:0", confidence=None):
        self.device = torch.device(device)
        checkpoint = torch.load(result_path(weights), map_location="cpu", weights_only=False)
        if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("steps", 0) < 1:
            raise ValueError("Expected a trained DINOv3 FPN Faster R-CNN checkpoint")
        if confidence is None:
            confidence = checkpoint.get("validation", {}).get("operating_point", {}).get("threshold")
            if confidence is None:
                raise ValueError("Checkpoint has no validation-selected threshold; specify one explicitly")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        self.confidence = float(confidence)
        self.model = build_model(checkpoint["config"], initialize=False)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval()
        self.metadata = dict(architecture=ARCHITECTURE, weights_sha256=sha256(weights),
            split_manifest_sha256=checkpoint["split_manifest_sha256"], confidence=self.confidence,
            score_type="uncalibrated", input="RGB only", center_definition="bounding_box_center")

    @torch.inference_mode()
    def detect(self, rgb):
        from .vision import Detection, validate_rgb
        rgb = validate_rgb(rgb)
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            prediction = self.model([tensor])[0]
        return [Detection(box, score, 0, "drone", ARCHITECTURE, "uncalibrated")
                for box, score in zip(prediction["boxes"].float().cpu().tolist(),
                                      prediction["scores"].float().cpu().tolist()) if score >= self.confidence]

    def reset(self):
        pass


