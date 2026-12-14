"""MediaPipe Pose Landmarker (Phase 6).

Two ways to use it:
  * estimate(frame, bbox) - pose for ONE tracked person, run on their box.
    The live pipeline does this, so each skeleton belongs to the right track.
  * estimate(frame)       - pose for the single person in the whole frame.
    The data-collection script uses this.

Either way, the result is in FRAME pixel coordinates, so features computed
in training and in live use are the same.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from shr.utils.geometry import crop_with_padding


class PoseEstimator:
    def __init__(self, model_path: str | Path, min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5, crop_padding: float = 0.15) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Pose model not found: {path}. Run: python scripts/download_models.py")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        # Load from bytes: avoids problems with non-ASCII folder names on Windows.
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self.crop_padding = crop_padding

    def estimate(self, frame: np.ndarray, bbox=None) -> np.ndarray | None:
        """Return a (33, 4) array [x_px, y_px, z, visibility], or None when no body is found."""
        if bbox is not None:
            crop, (x0, y0) = crop_with_padding(frame, bbox, self.crop_padding)
        else:
            crop, (x0, y0) = frame, (0, 0)
        if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
            return None
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return None
        ch, cw = crop.shape[:2]
        pts = result.pose_landmarks[0]
        arr = np.empty((len(pts), 4), dtype=np.float32)
        for i, lm in enumerate(pts):
            vis = lm.visibility if lm.visibility is not None else 1.0
            arr[i] = (lm.x * cw + x0, lm.y * ch + y0, lm.z, vis)
        return arr

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> PoseEstimator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
