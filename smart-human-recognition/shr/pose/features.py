"""Turn pose landmarks into numbers a classifier can learn from (Phase 7).

Why these features?
  * One still frame cannot tell walking from standing, so we describe a short
    WINDOW of frames (default 20 samples = 2 seconds).
  * People stand at different distances from the camera. Every length is
    divided by the person's torso length, so a child far away and an adult
    close up give similar numbers.
  * Movement is measured per SECOND, not per frame, so the camera frame rate
    does not change the features.

Per-frame features (32 numbers):
    12 key joints (x, y) relative to the hip centre / torso length    -> 24
    6 joint angles (knees, hips, elbows) in degrees                     -> 6
    trunk lean (0 = upright) and lower-body visibility                 -> 2

Window features (86 numbers):
    mean and standard deviation of the 32 per-frame features            -> 64
    min and max of the 6 joint angles                                   -> 12
    hip speed (mean, std, max), horizontal speed, vertical velocity     -> 5
    vertical / horizontal displacement and change of apparent size      -> 3
    ankle oscillation and step frequency (Hz)                           -> 2

Changing anything here changes FEATURE_VERSION; retrain the model afterwards.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from shr.pose import landmarks as L

FEATURE_VERSION = "v1"

KEY_JOINTS = [
    L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_ELBOW, L.RIGHT_ELBOW, L.LEFT_WRIST, L.RIGHT_WRIST,
    L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE,
]
ANGLES = {
    "left_knee": (L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE),
    "right_knee": (L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE),
    "left_hip": (L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE),
    "right_hip": (L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE),
    "left_elbow": (L.LEFT_SHOULDER, L.LEFT_ELBOW, L.LEFT_WRIST),
    "right_elbow": (L.RIGHT_SHOULDER, L.RIGHT_ELBOW, L.RIGHT_WRIST),
}
LOWER_BODY = [L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE]

FRAME_FEATURE_NAMES = (
    [f"{L.LANDMARK_NAMES[j]}_{axis}" for j in KEY_JOINTS for axis in ("x", "y")]
    + [f"angle_{name}" for name in ANGLES]
    + ["trunk_lean", "lower_body_visibility"]
)
_ANGLE_SLICE = slice(2 * len(KEY_JOINTS), 2 * len(KEY_JOINTS) + len(ANGLES))

WINDOW_FEATURE_NAMES = (
    [f"mean_{n}" for n in FRAME_FEATURE_NAMES]
    + [f"std_{n}" for n in FRAME_FEATURE_NAMES]
    + [f"min_angle_{n}" for n in ANGLES]
    + [f"max_angle_{n}" for n in ANGLES]
    + ["speed_mean", "speed_std", "speed_max", "horizontal_speed_mean", "vertical_velocity_mean"]
    + ["vertical_displacement", "horizontal_displacement", "log_scale_change"]
    + ["ankle_oscillation", "step_frequency_hz"]
)
SEQUENCE_FEATURE_NAMES = FRAME_FEATURE_NAMES + ["velocity_x", "velocity_y"]


# --------------------------------------------------------------------------- basics
def joint_angle(a, b, c) -> float:
    """Angle ABC in degrees (180 = straight line)."""
    a, b, c = (np.asarray(p, dtype=np.float64) for p in (a, b, c))
    ba, bc = a - b, c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-6:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))))


def body_reference(lm: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (hip centre (x, y), torso length in pixels)."""
    shoulder_mid = (lm[L.LEFT_SHOULDER, :2] + lm[L.RIGHT_SHOULDER, :2]) / 2.0
    hip_mid = (lm[L.LEFT_HIP, :2] + lm[L.RIGHT_HIP, :2]) / 2.0
    return hip_mid.astype(np.float64), float(np.linalg.norm(shoulder_mid - hip_mid))


def is_valid_pose(lm, min_visibility: float = 0.5) -> bool:
    """A pose is usable when the shoulders are visible and the torso has a sensible size."""
    if lm is None:
        return False
    lm = np.asarray(lm)
    if lm.shape != (33, 4) or not np.all(np.isfinite(lm[:, :2])):
        return False
    if float(lm[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER], 3].mean()) < min_visibility:
        return False
    return body_reference(lm)[1] > 5.0


def frame_features(lm: np.ndarray) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float64)
    hip, torso = body_reference(lm)
    torso = max(torso, 1e-3)
    coords = ((lm[KEY_JOINTS, :2] - hip) / torso).reshape(-1)
    angles = [joint_angle(lm[a, :2], lm[b, :2], lm[c, :2]) for a, b, c in ANGLES.values()]
    shoulder_mid = (lm[L.LEFT_SHOULDER, :2] + lm[L.RIGHT_SHOULDER, :2]) / 2.0
    v = shoulder_mid - hip
    trunk_lean = math.degrees(math.atan2(abs(v[0]), max(-v[1], 1e-6)))  # 0 = shoulders straight above hips
    lower_vis = float(lm[LOWER_BODY, 3].mean())
    return np.concatenate([coords, angles, [trunk_lean, lower_vis]]).astype(np.float32)


# --------------------------------------------------------------------------- windows
def _prepare(lms: Sequence, times: Sequence[float], min_visibility: float, max_missing_ratio: float):
    n = len(lms)
    if n < 2 or len(times) != n:
        return None
    valid = [is_valid_pose(x, min_visibility) for x in lms]
    n_valid = sum(valid)
    if n_valid < 2 or (n - n_valid) / n > max_missing_ratio:
        return None
    valid_idx = [i for i, ok in enumerate(valid) if ok]
    filled = [
        np.asarray(lms[i], dtype=np.float64) if valid[i]
        else np.asarray(lms[min(valid_idx, key=lambda k, i=i: abs(k - i))], dtype=np.float64)
        for i in range(n)
    ]
    return filled, np.asarray(times, dtype=np.float64)


def _motion(filled: list[np.ndarray], t: np.ndarray):
    refs = [body_reference(x) for x in filled]
    hips = np.stack([r[0] for r in refs])
    torso = np.array([max(r[1], 1e-3) for r in refs])
    scale = float(torso.mean())
    dt = np.clip(np.diff(t), 1e-2, None)
    vel = np.diff(hips, axis=0) / dt[:, None] / scale    # torso lengths per second
    return hips, torso, scale, vel


def window_features(lms: Sequence, times: Sequence[float], min_visibility: float = 0.5,
                    max_missing_ratio: float = 0.3) -> np.ndarray | None:
    """86 numbers describing one window, or None if too many frames had no usable pose."""
    prepared = _prepare(lms, times, min_visibility, max_missing_ratio)
    if prepared is None:
        return None
    filled, t = prepared
    feats = np.stack([frame_features(x) for x in filled]).astype(np.float64)
    hips, torso, scale, vel = _motion(filled, t)
    speed = np.linalg.norm(vel, axis=1)
    angles = feats[:, _ANGLE_SLICE]
    duration = max(float(t[-1] - t[0]), 1e-3)

    # Gait: the two ankles move up and down in turn while walking or running.
    gait = np.array([(x[L.LEFT_ANKLE, 1] - x[L.RIGHT_ANKLE, 1]) / scale for x in filled])
    gait = gait - gait.mean()
    signs = np.sign(np.where(np.abs(gait) < 0.05, 0.0, gait))
    nz = signs[signs != 0]
    crossings = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0
    step_frequency = crossings / (2.0 * duration)

    out = np.concatenate([
        feats.mean(axis=0), feats.std(axis=0), angles.min(axis=0), angles.max(axis=0),
        [speed.mean(), speed.std(), speed.max(), np.abs(vel[:, 0]).mean(), vel[:, 1].mean()],
        [(hips[-1, 1] - hips[0, 1]) / scale, abs(hips[-1, 0] - hips[0, 0]) / scale,
         math.log(torso[-1] / torso[0])],
        [gait.std(), step_frequency],
    ])
    return out.astype(np.float32)


def sequence_features(lms: Sequence, times: Sequence[float], min_visibility: float = 0.5,
                      max_missing_ratio: float = 0.3) -> np.ndarray | None:
    """(n, 34) array for sequence models such as an LSTM: per-frame features + hip velocity."""
    prepared = _prepare(lms, times, min_visibility, max_missing_ratio)
    if prepared is None:
        return None
    filled, t = prepared
    feats = np.stack([frame_features(x) for x in filled])
    _, _, _, vel = _motion(filled, t)
    vel = np.vstack([np.zeros((1, 2)), vel])
    return np.hstack([feats, vel]).astype(np.float32)


def resample_indices(times: Sequence[float], rate_hz: float) -> list[int]:
    """Pick frame indices so the samples are about 1/rate_hz seconds apart.

    Recordings are made at the camera's frame rate (e.g. 30 fps) but the live
    pipeline samples pose at `activity.sample_rate_hz`. Resampling makes the
    training windows cover the same amount of time as the live windows.
    """
    t = np.asarray(times, dtype=np.float64)
    if len(t) == 0:
        return []
    if len(t) == 1:
        return [0]
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate_hz)
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    left = idx - 1
    choose = np.where(np.abs(t[left] - grid) <= np.abs(t[idx] - grid), left, idx)
    out: list[int] = []
    for i in choose.tolist():
        if not out or out[-1] != i:
            out.append(int(i))
    return out
