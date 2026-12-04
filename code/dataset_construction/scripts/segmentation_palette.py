"""Fixed AirSim instance-segmentation colors for up to ten group members.

Source: https://microsoft.github.io/AirSim/seg_rgbs.txt (IDs 43 through 52).
Colors are RGB; OpenCV's decoded PNG arrays must be converted BGR -> RGB
before matching against this table. No renderer or API calls occur here.
"""

SEGMENTATION_IDS = list(range(43, 53))
SEGMENTATION_COLORS_RGB = [
    [207, 229, 90],
    [125, 75, 48],
    [98, 55, 74],
    [126, 129, 238],
    [222, 153, 109],
    [85, 152, 34],
    [173, 69, 31],
    [37, 128, 125],
    [58, 19, 33],
    [134, 57, 119],
]
