"""Load a trained activity model and classify a window of poses in the live pipeline.

The saved model file (a "bundle") stores the window size and sample rate it was
trained with, so live use always matches training.

Security note: .joblib and .pt files can run code when loaded.
Only load model files that you trained yourself.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np

from shr.pose.features import FEATURE_VERSION, window_features

log = logging.getLogger(__name__)


class ActivityClassifier:
    kind = "sklearn"

    def __init__(self, bundle: dict) -> None:
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.classes = [str(c) for c in self.pipeline.classes_]
        self.window_size = int(bundle["window_size"])
        self.stride = int(bundle.get("stride", 5))
        self.sample_rate_hz = float(bundle["sample_rate_hz"])
        self.min_visibility = float(bundle.get("min_visibility", 0.5))
        self.max_missing_ratio = float(bundle.get("max_missing_ratio", 0.3))
        self.name = str(bundle.get("model_name", "sklearn"))

    @staticmethod
    def load(path: str | Path):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Activity model not found: {p}. Train one with: python scripts/train_activity.py")
        if p.suffix == ".pt":
            from shr.activity.lstm import LSTMActivityClassifier
            return LSTMActivityClassifier.load(p)
        bundle = joblib.load(p)
        if not isinstance(bundle, dict) or "pipeline" not in bundle:
            raise ValueError(f"{p} is not an activity model bundle. Train one with scripts/train_activity.py")
        if bundle.get("feature_version") != FEATURE_VERSION:
            log.warning("Activity model was trained with features %s but the code uses %s. Retrain the model.",
                        bundle.get("feature_version"), FEATURE_VERSION)
        return ActivityClassifier(bundle)

    def predict(self, lms: Sequence[np.ndarray | None], times: Sequence[float]) -> tuple[str, float] | None:
        """Return (activity, probability) for one window, or None if the poses were not usable."""
        x = window_features(lms, times, self.min_visibility, self.max_missing_ratio)
        if x is None:
            return None
        proba = self.pipeline.predict_proba(x.reshape(1, -1))[0]
        i = int(np.argmax(proba))
        return self.classes[i], float(proba[i])
