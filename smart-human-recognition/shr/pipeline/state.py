"""Everything the pipeline remembers about one tracked person."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from shr.activity.smoothing import LabelSmoother
from shr.alerts.head_pose import HeadOrientation
from shr.face.detector import FaceDetection
from shr.face.identity import TrackIdentity
from shr.tracking.detector import Detection


@dataclass
class TrackState:
    track_id: int
    bbox: np.ndarray
    conf: float
    first_seen: float
    last_seen: float
    window_size: int = 20
    smoothing: int = 3
    min_confidence: float = 0.5

    # identity (from faces only - the track ID itself is never an identity)
    identity: TrackIdentity = field(default_factory=TrackIdentity)
    student_name: str | None = None
    face: FaceDetection | None = None

    # pose and activity
    landmarks: np.ndarray | None = None
    last_pose_time: float = -1e12
    samples_since_prediction: int = 0
    activity: str | None = None
    activity_conf: float = 0.0
    activity_since: float | None = None
    head: HeadOrientation | None = None
    # posture observations (shr.alerts.body_pose), refreshed with each pose sample
    hand_raised: bool = False
    lean: float | None = None
    hands_hidden: bool = False
    # True while another tracked person is very close (box centres, see alerts.close_person_ratio)
    close_person: bool = False

    # objects, zones, alerts
    objects: list[Detection] = field(default_factory=list)
    watched_object: Detection | None = None
    restricted_zone: str | None = None
    seat: str | None = None                # exam seat the person is in (exam.seats), if any
    alert_priority: str | None = None
    alert_until: float = 0.0

    pose_times: deque = field(init=False)
    pose_landmarks: deque = field(init=False)
    smoother: LabelSmoother = field(init=False)

    def __post_init__(self) -> None:
        self.pose_times = deque(maxlen=self.window_size)
        self.pose_landmarks = deque(maxlen=self.window_size)
        self.smoother = LabelSmoother(self.smoothing, self.min_confidence)

    @property
    def student_id(self) -> int | None:
        """Only a CONFIRMED identity counts."""
        return self.identity.student_id if self.identity.status == "matched" else None

    @property
    def foot_point(self) -> tuple[float, float]:
        return (float(self.bbox[0] + self.bbox[2]) / 2.0, float(self.bbox[3]))
