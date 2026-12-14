"""SYNTHETIC stick-figure recordings - for testing the code only.

These fake recordings let you run the whole training pipeline before you have
collected real data. They are far too simple to describe real people.
NEVER report accuracy from synthetic data in your project report.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from shr.activity.dataset import save_recording
from shr.pose import landmarks as L

CLASS_PARAMS: dict[str, dict] = {
    "standing":   dict(freq=0.3, thigh_amp=2, knee_flex=3, arm_amp=3, speed=0.0, climb=0.0, lean=2, bob=0.01),
    "sitting":    dict(freq=0.2, thigh_amp=2, knee_flex=0, arm_amp=3, speed=0.0, climb=0.0, lean=8, bob=0.0,
                       base_thigh=85, fixed_shin=0, arm_base=40, elbow=60),
    "walking":    dict(freq=1.8, thigh_amp=25, knee_flex=30, arm_amp=20, speed=1.4, climb=0.0, lean=4, bob=0.04),
    "running":    dict(freq=2.8, thigh_amp=45, knee_flex=70, arm_amp=40, speed=3.5, climb=0.0, lean=12, bob=0.10,
                       elbow=80),
    "upstairs":   dict(freq=1.1, thigh_amp=30, knee_flex=55, arm_amp=12, speed=0.8, climb=-0.55, lean=10, bob=0.03,
                       base_thigh=20),
    "downstairs": dict(freq=1.3, thigh_amp=20, knee_flex=35, arm_amp=12, speed=0.8, climb=0.55, lean=-3, bob=0.05,
                       base_thigh=5),
}


def _segment(start: np.ndarray, angle_deg: float, length: float, d: int) -> np.ndarray:
    """End point of a limb. Angle 0 = straight down, positive = forward (walking direction d)."""
    a = math.radians(angle_deg)
    return start + length * np.array([d * math.sin(a), math.cos(a)])


def synthetic_pose(t: float, p: dict, size: float, d: int, hip0: np.ndarray, amp: float = 1.0,
                   freq_mult: float = 1.0) -> np.ndarray:
    ph = 2 * math.pi * p["freq"] * freq_mult * t
    hip = hip0 + np.array([d * p["speed"] * size * t, p["climb"] * size * t + p["bob"] * size * math.sin(2 * ph)])
    lean = math.radians(p["lean"])
    up = np.array([d * math.sin(lean), -math.cos(lean)])
    shoulder_mid = hip + size * up

    lm = np.zeros((33, 4), dtype=np.float32)
    lm[:, 3] = 0.95

    base_thigh = p.get("base_thigh", 0.0)
    for side, phase in (("left", 0.0), ("right", math.pi)):
        thigh = base_thigh + amp * p["thigh_amp"] * math.sin(ph + phase)
        flex = amp * p["knee_flex"] * (0.5 + 0.5 * math.sin(ph + phase - math.pi / 2))
        shin = p["fixed_shin"] if "fixed_shin" in p else thigh - flex
        sx = 0.12 * size if side == "left" else -0.12 * size
        hip_pt = hip + np.array([sx, 0.0])
        knee = _segment(hip_pt, thigh, 0.95 * size, d)
        ankle = _segment(knee, shin, 0.9 * size, d)
        heel = ankle + np.array([-0.08 * size * d, 0.03 * size])
        foot = ankle + np.array([0.22 * size * d, 0.05 * size])
        sh = shoulder_mid + np.array([0.2 * size if side == "left" else -0.2 * size, 0.0])
        arm = p.get("arm_base", 0.0) + amp * p["arm_amp"] * math.sin(ph + phase + math.pi)
        elbow = _segment(sh, arm, 0.6 * size, d)
        wrist = _segment(elbow, arm + p.get("elbow", 15), 0.55 * size, d)
        idx = {
            "left": (L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE, L.LEFT_HEEL, L.LEFT_FOOT, L.LEFT_SHOULDER,
                     L.LEFT_ELBOW, L.LEFT_WRIST, 17, 19, 21),
            "right": (L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE, L.RIGHT_HEEL, L.RIGHT_FOOT, L.RIGHT_SHOULDER,
                      L.RIGHT_ELBOW, L.RIGHT_WRIST, 18, 20, 22),
        }[side]
        for j, pt in zip(idx[:8], (hip_pt, knee, ankle, heel, foot, sh, elbow, wrist), strict=True):
            lm[j, :2] = pt
        for j, off in zip(idx[8:], ((-0.03, 0.05), (0.0, 0.07), (0.03, 0.04)), strict=True):
            lm[j, :2] = wrist + size * np.array(off)

    nose = shoulder_mid + up * 0.45 * size + np.array([0.02 * size * d, 0.0])
    lm[L.NOSE, :2] = nose
    for j, off in ((1, (0.03, -0.04)), (2, (0.05, -0.04)), (3, (0.07, -0.04)), (4, (-0.03, -0.04)),
                   (5, (-0.05, -0.04)), (6, (-0.07, -0.04)), (7, (0.1, -0.02)), (8, (-0.1, -0.02)),
                   (9, (0.04, 0.06)), (10, (-0.04, 0.06))):
        lm[j, :2] = nose + size * np.array(off)
    return lm


def make_synthetic_recordings(out_dir: str | Path, participants: int = 6, clips_per_class: int = 3,
                              seed: int = 0, classes: list[str] | None = None) -> list[Path]:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    classes = classes or list(CLASS_PARAMS)
    paths = []
    for p_idx in range(participants):
        pid = f"SYN{p_idx + 1:02d}"
        size = rng.uniform(80, 150)
        amp = rng.uniform(0.8, 1.2)
        freq_mult = rng.uniform(0.85, 1.15)
        for label in classes:
            params = CLASS_PARAMS[label]
            for clip in range(clips_per_class):
                d = int(rng.choice([-1, 1]))
                fps = rng.uniform(20, 30)
                duration = rng.uniform(6, 9)
                n = int(duration * fps)
                times = np.cumsum(np.full(n, 1.0 / fps) + rng.normal(0, 0.002, n))
                times -= times[0]
                hip0 = np.array([640 - d * 300 + rng.normal(0, 40), 380 + rng.normal(0, 30)])
                lms = []
                for t in times:
                    if rng.random() < 0.03:
                        lms.append(None)  # simulate a missed detection
                        continue
                    lm = synthetic_pose(float(t), params, size, d, hip0, amp, freq_mult)
                    lm[:, :2] += rng.normal(0, 0.015 * size, (33, 2))
                    lm[:, 3] = np.clip(rng.normal(0.93, 0.03, 33), 0, 1)
                    lms.append(lm)
                path = out_dir / f"{pid}_S1_{label}_{clip + 1}.csv"
                paths.append(save_recording(path, pid, "S1", label, times, lms))
    return paths
