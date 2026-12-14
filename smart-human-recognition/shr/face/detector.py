"""Face detection with OpenCV's YuNet model (fast on a CPU).

YuNet returns, for each face, 15 numbers:
    x, y, w, h, then 5 landmarks (right eye, left eye, nose tip,
    right mouth corner, left mouth corner) as x/y pairs, then a score.
The SFace recogniser needs this exact row to align the face.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FaceDetection:
    bbox: np.ndarray        # [x1, y1, x2, y2] in frame pixels
    landmarks: np.ndarray   # (5, 2)
    score: float
    raw: np.ndarray         # the 15-value YuNet row, in frame pixels

    @property
    def size(self) -> float:
        return float(min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))

    @property
    def center(self) -> tuple[float, float]:
        return (float(self.bbox[0] + self.bbox[2]) / 2.0, float(self.bbox[1] + self.bbox[3]) / 2.0)


class FaceDetector:
    def __init__(self, model_path: str | Path, score_threshold: float = 0.8, nms_threshold: float = 0.3,
                 top_k: int = 50, max_side: int = 960) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Face detector model not found: {path}. Run: python scripts/download_models.py")
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold, nms_threshold, top_k)
        self._input_size: tuple[int, int] | None = None
        self.max_side = max_side

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        h, w = frame.shape[:2]
        scale = 1.0
        img = frame
        if max(h, w) > self.max_side:  # detect on a smaller copy for speed, then scale back
            scale = self.max_side / float(max(h, w))
            img = cv2.resize(frame, (int(w * scale), int(h * scale)))
        ih, iw = img.shape[:2]
        if self._input_size != (iw, ih):
            self._det.setInputSize((iw, ih))
            self._input_size = (iw, ih)
        _, faces = self._det.detect(img)
        if faces is None:
            return []
        out: list[FaceDetection] = []
        for row in faces:
            raw = np.asarray(row, dtype=np.float32).copy()
            raw[:14] /= scale
            x, y, fw, fh = raw[:4]
            out.append(FaceDetection(
                bbox=np.array([x, y, x + fw, y + fh], dtype=np.float32),
                landmarks=raw[4:14].reshape(5, 2).copy(),
                score=float(raw[14]),
                raw=raw,
            ))
        return out
