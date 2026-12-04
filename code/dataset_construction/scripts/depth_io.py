"""Metric uint16 PNG depth: centimetres; zero invalid, 65535 out of range."""
from pathlib import Path
import cv2
import numpy as np

DEPTH_METADATA = dict(
    depth_storage="png_uint16", depth_dtype="uint16", depth_unit="centimeter",
    depth_scale_to_m=0.01, depth_invalid_value=0, depth_saturated_value=65535,
    depth_max_valid_m=655.34,
    depth_invalid_policy="0=nonfinite/nonpositive; 65535=over 655.34m; valid pixels 1..65534",
    depth_quantization="nearest centimetre; positive values below 0.01m are encoded as 1",
    depth_preview_enabled=False,
)

def encode_depth_png(depth_m):
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("Depth must be a 2D array")
    result = np.zeros(depth.shape, dtype=np.uint16)
    positive = np.isfinite(depth) & (depth > 0)
    result[positive & (depth > DEPTH_METADATA["depth_max_valid_m"])] = 65535
    valid = positive & (depth <= DEPTH_METADATA["depth_max_valid_m"])
    result[valid] = np.clip(np.rint(depth[valid] * 100.0), 1, 65534).astype(np.uint16)
    return result

def write_depth_png(path, depth_m):
    encoded = encode_depth_png(depth_m)
    if not cv2.imwrite(str(path), encoded):
        raise OSError("Could not save depth PNG: " + str(path))
    return encoded

def read_depth(path, metadata=None):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() != ".png":
        raise ValueError("Unsupported depth storage: " + str(path))
    encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if encoded is None or encoded.ndim != 2 or encoded.dtype != np.uint16:
        raise ValueError("Expected a single-channel uint16 depth PNG: " + str(path))
    meta = metadata or DEPTH_METADATA
    scale = float(meta.get("depth_scale_to_m", 0.01))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid depth scale")
    depth = encoded.astype(np.float32) * scale
    depth[(encoded == int(meta.get("depth_invalid_value", 0))) |
          (encoded == int(meta.get("depth_saturated_value", 65535)))] = np.nan
    return depth

