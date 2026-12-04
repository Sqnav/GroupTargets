"""Reuse the pure geometry file without initializing the detector/OpenCV package."""
import importlib.util
from pathlib import Path
import sys

SOURCE=Path(__file__).resolve().parents[2]/'uav_vision/scripts/geometry.py'
NAME='_fusion_shared_uav_geometry'
if NAME not in sys.modules:
    spec=importlib.util.spec_from_file_location(NAME,SOURCE)
    module=importlib.util.module_from_spec(spec)
    sys.modules[NAME]=module
    spec.loader.exec_module(module)
match_boxes=sys.modules[NAME].match_boxes
rotation_wxyz=sys.modules[NAME].rotation_wxyz
