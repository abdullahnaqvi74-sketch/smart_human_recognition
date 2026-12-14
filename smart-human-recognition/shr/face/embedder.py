"""Face embeddings with OpenCV's SFace model.

An embedding is a list of 128 numbers that describes a face. Two photos of
the same person give embeddings that point in a similar direction, so we
compare them with cosine similarity (1.0 = identical, 0 = unrelated).

To try ArcFace or FaceNet later, write another class with the same
`model_name` attribute and `embed(frame, face)` method (see docs/EXTENDING.md).
Templates from different models must never be mixed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from shr.face.detector import FaceDetection


class FaceEmbedder:
    model_name = "sface_2021dec"
    dim = 128

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Face recogniser model not found: {path}. Run: python scripts/download_models.py")
        self._rec = cv2.FaceRecognizerSF.create(str(path), "")

    def align(self, frame: np.ndarray, face: FaceDetection) -> np.ndarray:
        """Return the 112x112 aligned face crop the model uses."""
        return self._rec.alignCrop(frame, face.raw)

    def embed(self, frame: np.ndarray, face: FaceDetection) -> np.ndarray:
        feat = self._rec.feature(self.align(frame, face))
        v = np.asarray(feat, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v
