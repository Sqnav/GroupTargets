"""DINOv3 RGB detection, training and evaluation."""
from .scripts.vision import Detection, read_rgb, validate_rgb
__all__ = ["Detection", "read_rgb", "validate_rgb", "DINOv3Detector"]

def __getattr__(name):
    if name == 'DINOv3Detector':
        from .scripts.dinov3_inference import DINOv3Detector
        return DINOv3Detector
    raise AttributeError(name)
