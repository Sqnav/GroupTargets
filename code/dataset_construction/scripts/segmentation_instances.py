"""Exact CPU extraction of instance pixels and boxes from an RGB label image.

Create one ``InstanceExtractor`` per fixed group palette and reuse it for every
frame. Its 16 MiB lookup table is built once; extraction supports the negative
channel stride of AirSim's BGR buffer viewed as RGB without copying that buffer.
No color tolerance, morphology, or visibility threshold is applied.
"""

import numpy as np


class InstanceExtractor:
    """Map up to ten distinct RGB colors to counts and ``[x, y, w, h]`` boxes.

    Results follow the input color order. Missing colors have count zero and box
    ``None``. Empty palettes and empty images are supported. Colors must contain
    three integers in [0, 255]; duplicate colors cannot identify distinct targets
    and are rejected instead of silently assigning the pixels to one target.
    """

    def __init__(self, colors):
        try:
            palette = np.asarray(colors)
        except (TypeError, ValueError) as exc:
            raise ValueError("colors must be an N x 3 integer RGB palette") from exc
        if palette.shape == (0,):
            palette = np.empty((0, 3), dtype=np.uint8)
        if palette.ndim != 2 or palette.shape[1] != 3:
            raise ValueError("colors must be an N x 3 integer RGB palette")
        if len(palette) > 10:
            raise ValueError("colors must contain at most ten target colors")
        if not np.issubdtype(palette.dtype, np.integer):
            raise ValueError("RGB colors must contain integers in [0, 255]")
        if np.any(palette < 0) or np.any(palette > 255):
            raise ValueError("RGB colors must contain integers in [0, 255]")

        self.colors = tuple(tuple(int(channel) for channel in color) for color in palette)
        if len(set(self.colors)) != len(self.colors):
            raise ValueError("Duplicate RGB colors cannot identify distinct targets")
        self._color_to_instance = np.zeros(1 << 24, dtype=np.uint8)
        for instance_id, (red, green, blue) in enumerate(self.colors, 1):
            self._color_to_instance[(red << 16) | (green << 8) | blue] = instance_id
        self._color_to_instance.flags.writeable = False

    def extract(self, seg):
        """Return ``(list[int], list[box | None])`` from a uint8 H x W x 3 view.

        All image pixels are looked up together. Per-target box reductions only
        inspect matched pixels, rather than rescanning the full RGB image once
        per target. Neither the supplied image nor the lookup table is changed.
        """
        seg = np.asarray(seg)
        if seg.dtype != np.uint8:
            raise TypeError("seg must have dtype uint8; colors are matched exactly")
        if seg.ndim != 3 or seg.shape[2] != 3:
            raise ValueError("seg must have shape H x W x 3 in RGB channel order")
        count = len(self.colors)
        if count == 0:
            return [], []

        codes = ((seg[:, :, 0].astype(np.uint32) << 16)
                 | (seg[:, :, 1].astype(np.uint32) << 8)
                 | seg[:, :, 2].astype(np.uint32))
        labels = self._color_to_instance[codes]
        yy, xx = np.nonzero(labels)
        instance_ids = labels[yy, xx]
        pixels = np.bincount(instance_ids, minlength=count + 1)[1:].tolist()
        boxes = []
        for instance_id, pixel_count in enumerate(pixels, 1):
            if pixel_count == 0:
                boxes.append(None)
                continue
            matched = instance_ids == instance_id
            x, y = xx[matched], yy[matched]
            boxes.append([int(x.min()), int(y.min()),
                          int(x.max() - x.min() + 1), int(y.max() - y.min() + 1)])
        return pixels, boxes
