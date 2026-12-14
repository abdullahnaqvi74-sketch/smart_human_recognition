"""Bounding-box helpers. A box is [x1, y1, x2, y2] in pixels (top-left, bottom-right)."""

from __future__ import annotations

import numpy as np


def bbox_area(b) -> float:
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


def bbox_center(b) -> tuple[float, float]:
    return (float(b[0] + b[2]) / 2.0, float(b[1] + b[3]) / 2.0)


def point_in_bbox(pt, b) -> bool:
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def expand_bbox(b, ratio: float) -> np.ndarray:
    """Grow a box by `ratio` of its width/height on every side."""
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] - w * ratio, b[1] - h * ratio, b[2] + w * ratio, b[3] + h * ratio], dtype=np.float32)


def clip_bbox(b, width: int, height: int) -> np.ndarray:
    return np.array(
        [np.clip(b[0], 0, width), np.clip(b[1], 0, height), np.clip(b[2], 0, width), np.clip(b[3], 0, height)],
        dtype=np.float32,
    )


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = bbox_area(a) + bbox_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def crop_with_padding(frame: np.ndarray, b, pad: float = 0.0) -> tuple[np.ndarray, tuple[int, int]]:
    """Cut a (padded) box out of a frame.

    Returns the crop and the (x, y) offset of the crop inside the frame, so
    coordinates found in the crop can be moved back into frame coordinates.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clip_bbox(expand_bbox(b, pad), w, h).astype(int)
    if x2 <= x1 or y2 <= y1:
        return frame[0:0, 0:0], (int(x1), int(y1))
    return frame[y1:y2, x1:x2], (int(x1), int(y1))
