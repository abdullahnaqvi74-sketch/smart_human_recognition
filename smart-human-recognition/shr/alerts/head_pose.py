"""Rough head orientation from pose landmarks.

    yaw   = how far the nose is from the middle of the two ears, divided by the
            ear distance. About 0 when facing the camera; grows when the head turns.
    pitch = how far the nose is below the ear line, divided by shoulder width.
            Grows when the person looks down.

These are simple ratios, not angles. The right thresholds depend on camera
height and distance: turn on `processing.debug_overlay` to see the numbers
live and set `alerts.yaw_threshold` / `alerts.pitch_down_threshold`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shr.pose import landmarks as L


@dataclass
class HeadOrientation:
    label: str      # forward | turned | down | unknown
    yaw: float = 0.0
    pitch: float = 0.0


def estimate_head_orientation(lm: np.ndarray | None, yaw_threshold: float = 0.35,
                              pitch_down_threshold: float = 0.22, min_visibility: float = 0.5) -> HeadOrientation:
    if lm is None:
        return HeadOrientation("unknown")
    nose, le, re = lm[L.NOSE], lm[L.LEFT_EAR], lm[L.RIGHT_EAR]
    ls, rs = lm[L.LEFT_SHOULDER], lm[L.RIGHT_SHOULDER]
    if nose[3] < min_visibility:
        return HeadOrientation("unknown")  # face not visible, e.g. back to the camera

    shoulder_w = float(abs(ls[0] - rs[0]))
    torso = float(np.linalg.norm((ls[:2] + rs[:2]) / 2 - (lm[L.LEFT_HIP, :2] + lm[L.RIGHT_HIP, :2]) / 2))
    scale = max(shoulder_w, 0.5 * torso, 1.0)

    left_ok, right_ok = le[3] >= min_visibility, re[3] >= min_visibility
    if left_ok and right_ok:
        ear_mid = (le[:2] + re[:2]) / 2.0
        ear_dist = max(float(abs(le[0] - re[0])), 1e-3)
        yaw = float((nose[0] - ear_mid[0]) / ear_dist)
        ear_y = float(ear_mid[1])
    elif left_ok or right_ok:
        yaw = 1.0 if left_ok else -1.0  # only one ear visible: the head is turned well to one side
        ear_y = float(le[1] if left_ok else re[1])
    else:
        return HeadOrientation("unknown")

    pitch = float((nose[1] - ear_y) / scale)
    if abs(yaw) >= yaw_threshold:
        label = "turned"
    elif pitch >= pitch_down_threshold:
        label = "down"
    else:
        label = "forward"
    return HeadOrientation(label, yaw, pitch)
