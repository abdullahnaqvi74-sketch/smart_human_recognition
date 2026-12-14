"""Simple body-posture observations from pose landmarks (Phase 9, exam-mode indicators).

Each function looks at ONE set of 33 landmarks and reports a plain observation:

    hand_raised      a wrist is clearly above its shoulder
    lean_side        how far the shoulders sit to the side of the hips (0 = upright)
    hands_hidden     both shoulders are visible but neither wrist is

They describe what the camera sees, never what it means. A raised hand usually
means "I need help"; a hidden hand is often just resting on a lap. That is why
every indicator only becomes a review item after a minimum duration, and a
person always decides what to do with it.

All ratios are divided by body size (shoulder width or torso length), so they do
not change when a person sits closer to or further from the camera.
"""

from __future__ import annotations

import numpy as np

from shr.pose import landmarks as L


def _visible(lm: np.ndarray, idx: int, min_visibility: float) -> bool:
    return bool(lm[idx, 3] >= min_visibility)


def _shoulder_width(lm: np.ndarray) -> float:
    return max(float(np.linalg.norm(lm[L.LEFT_SHOULDER, :2] - lm[L.RIGHT_SHOULDER, :2])), 1.0)


def hand_raised(lm: np.ndarray | None, margin: float = 0.3, min_visibility: float = 0.5) -> bool:
    """True when a visible wrist is above its own shoulder by `margin` x shoulder width.

    The margin stops a hand resting on the head or touching the face from counting.
    """
    if lm is None:
        return False
    lift = margin * _shoulder_width(lm)
    for wrist, shoulder in ((L.LEFT_WRIST, L.LEFT_SHOULDER), (L.RIGHT_WRIST, L.RIGHT_SHOULDER)):
        if _visible(lm, wrist, min_visibility) and _visible(lm, shoulder, min_visibility):
            if lm[wrist, 1] < lm[shoulder, 1] - lift:  # y grows downwards, so "above" means smaller y
                return True
    return False


def lean_side(lm: np.ndarray | None, min_visibility: float = 0.5) -> float | None:
    """Sideways lean: shoulder-centre x minus hip-centre x, divided by torso length.

    Positive = leaning towards the right of the IMAGE, negative = towards the left.
    Returns None when the shoulders or hips are not visible (e.g. hips hidden by a desk).
    """
    if lm is None:
        return None
    needed = (L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP)
    if not all(_visible(lm, i, min_visibility) for i in needed):
        return None
    shoulder_mid = (lm[L.LEFT_SHOULDER, :2] + lm[L.RIGHT_SHOULDER, :2]) / 2.0
    hip_mid = (lm[L.LEFT_HIP, :2] + lm[L.RIGHT_HIP, :2]) / 2.0
    torso = float(np.linalg.norm(shoulder_mid - hip_mid))
    if torso < 1.0:
        return None
    return float((shoulder_mid[0] - hip_mid[0]) / torso)


def hands_hidden(lm: np.ndarray | None, min_visibility: float = 0.5) -> bool:
    """True when both shoulders are visible but neither wrist is (hands out of view)."""
    if lm is None:
        return False
    if not (_visible(lm, L.LEFT_SHOULDER, min_visibility) and _visible(lm, L.RIGHT_SHOULDER, min_visibility)):
        return False  # person not facing the camera properly: say nothing
    return not (_visible(lm, L.LEFT_WRIST, min_visibility) or _visible(lm, L.RIGHT_WRIST, min_visibility))


def image_side(value: float) -> str:
    """Words for a signed ratio: positive is the right of the image."""
    return "right" if value > 0 else "left"
