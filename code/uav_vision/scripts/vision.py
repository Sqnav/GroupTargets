"""Shared RGB validation and DINOv3 detection records."""
from dataclasses import dataclass, field
from typing import Optional, Sequence
import cv2
import numpy as np

def validate_rgb(rgb):
    rgb=np.asarray(rgb)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("Expected RGB uint8 [height,width,3]")
    if min(rgb.shape[:2])<4: raise ValueError("Image too small")
    return np.ascontiguousarray(rgb)

def read_rgb(path):
    bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

@dataclass
class Detection:
    bbox_xyxy: Sequence[float]
    score: float
    class_id: int=0
    label: str="drone"
    source: str="custom"
    score_type: str="uncalibrated"
    feature: Optional[np.ndarray]=field(default=None,repr=False)
    @property
    def center_px(self):
        box=np.asarray(self.bbox_xyxy,dtype=float)
        return (box[:2]+box[2:])/2.
