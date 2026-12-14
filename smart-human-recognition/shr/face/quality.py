"""Quality checks for enrolment photos (Phase 4).

Bad enrolment photos cause false matches later, so each photo must show
exactly one face that is large, sharp and evenly lit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from shr.face.detector import FaceDetection
from shr.utils.geometry import crop_with_padding


@dataclass
class QualityReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    face: FaceDetection | None = None
    sharpness: float = 0.0
    brightness: float = 0.0


def check_face_quality(frame: np.ndarray, faces: list[FaceDetection], min_face_size: int = 100,
                       min_sharpness: float = 60.0, min_score: float = 0.9) -> QualityReport:
    if not faces:
        return QualityReport(False, ["No face found. Look at the camera in good light."])
    if len(faces) > 1:
        return QualityReport(False, ["More than one face is visible. Only the person being enrolled should be in the photo."])
    face = faces[0]
    reasons: list[str] = []
    if face.size < min_face_size:
        reasons.append(f"Face is too small ({face.size:.0f}px; needs {min_face_size}px). Move closer to the camera.")
    if face.score < min_score:
        reasons.append("The face is not clear enough. Look straight at the camera.")
    crop, _ = crop_with_padding(frame, face.bbox)
    if crop.size == 0:
        return QualityReport(False, ["Face is at the edge of the image. Move to the centre."], face)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    if sharpness < min_sharpness:
        reasons.append(f"Photo is blurry (sharpness {sharpness:.0f}; needs {min_sharpness:.0f}). Hold still.")
    if brightness < 50:
        reasons.append("Photo is too dark. Add light in front of the face.")
    elif brightness > 215:
        reasons.append("Photo is too bright. Avoid strong light behind or on the face.")
    return QualityReport(not reasons, reasons, face, sharpness, brightness)
