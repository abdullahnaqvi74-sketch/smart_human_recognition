"""Activity recordings on disk, and turning them into training windows.

One recording = one CSV file = one person doing ONE activity for a few seconds.
Columns:
    participant, session, label, frame, t, x0, y0, z0, v0, ..., x32, y32, z32, v32
Rows where no pose was found have empty landmark values.

Keep the participant ID on every file. Training splits by participant, so the
model is tested on people it has never seen (no "dataset leakage").
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from shr.pose.features import resample_indices, sequence_features, window_features
from shr.pose.landmarks import NUM_LANDMARKS

log = logging.getLogger(__name__)

META_COLUMNS = ["participant", "session", "label", "frame", "t"]
LM_COLUMNS = [f"{c}{i}" for i in range(NUM_LANDMARKS) for c in ("x", "y", "z", "v")]


@dataclass
class Recording:
    path: Path
    participant: str
    session: str
    label: str
    times: np.ndarray       # (n,) seconds
    landmarks: np.ndarray   # (n, 33, 4); NaN rows where no pose was found

    def landmark_list(self) -> list[np.ndarray | None]:
        return [None if np.isnan(f[:, :2]).any() else f for f in self.landmarks]

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0


def save_recording(path: str | Path, participant: str, session: str, label: str,
                   times: Sequence[float], landmarks: Sequence[np.ndarray | None]) -> Path:
    path = Path(path)
    n = len(times)
    lm = np.full((n, NUM_LANDMARKS * 4), np.nan, dtype=np.float32)
    for i, frame_lm in enumerate(landmarks):
        if frame_lm is not None:
            lm[i] = np.asarray(frame_lm, dtype=np.float32).reshape(-1)
    df = pd.DataFrame(lm, columns=LM_COLUMNS)
    df.insert(0, "t", np.asarray(times, dtype=np.float64))
    df.insert(0, "frame", np.arange(n))
    df.insert(0, "label", label)
    df.insert(0, "session", session)
    df.insert(0, "participant", participant)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.4f")
    return path


def load_recording(path: str | Path) -> Recording:
    df = pd.read_csv(path)
    missing = [c for c in META_COLUMNS + LM_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing[:5]}...")
    if df.empty:
        raise ValueError("file has no rows")
    labels = df["label"].astype(str).unique()
    if len(labels) != 1:
        raise ValueError(f"one activity per file expected, found {list(labels)}")
    landmarks = df[LM_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, NUM_LANDMARKS, 4)
    return Recording(Path(path), str(df["participant"].iloc[0]), str(df["session"].iloc[0]), str(labels[0]),
                     df["t"].to_numpy(dtype=np.float64), landmarks)


def load_recordings(folder: str | Path) -> list[Recording]:
    folder = Path(folder)
    recs: list[Recording] = []
    for f in sorted(folder.rglob("*.csv")):
        try:
            recs.append(load_recording(f))
        except Exception as exc:  # keep going; report the bad file
            log.warning("Skipping %s: %s", f, exc)
    return recs


def iter_windows(rec: Recording, window_size: int, stride: int, sample_rate_hz: float):
    """Yield (landmarks, times) windows after resampling the recording to sample_rate_hz."""
    idx = resample_indices(rec.times, sample_rate_hz)
    lms = rec.landmark_list()
    sel_lms = [lms[i] for i in idx]
    sel_t = rec.times[idx]
    for start in range(0, len(idx) - window_size + 1, stride):
        yield sel_lms[start:start + window_size], sel_t[start:start + window_size]


@dataclass
class WindowDataset:
    X: np.ndarray           # (m, 86) window features, or (m, window, 34) sequences
    y: np.ndarray           # (m,) activity labels
    groups: np.ndarray      # (m,) participant IDs
    recording_ids: np.ndarray
    skipped: int


def build_window_dataset(recordings: Iterable[Recording], window_size: int, stride: int, sample_rate_hz: float,
                         min_visibility: float = 0.5, max_missing_ratio: float = 0.3,
                         sequences: bool = False) -> WindowDataset:
    fn = sequence_features if sequences else window_features
    X, y, groups, rec_ids = [], [], [], []
    skipped = 0
    for k, rec in enumerate(recordings):
        for lms, t in iter_windows(rec, window_size, stride, sample_rate_hz):
            f = fn(lms, t, min_visibility, max_missing_ratio)
            if f is None:
                skipped += 1
                continue
            X.append(f)
            y.append(rec.label)
            groups.append(rec.participant)
            rec_ids.append(k)
    if X:
        X_arr = np.stack(X).astype(np.float32)
    else:
        X_arr = np.zeros((0, window_size, 34) if sequences else (0, 86), dtype=np.float32)
    return WindowDataset(X_arr, np.array(y), np.array(groups), np.array(rec_ids), skipped)
