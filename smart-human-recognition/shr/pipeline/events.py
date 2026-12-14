"""Events the pipeline produces. The database writer thread turns them into rows.

Times are Unix timestamps (time.time()); images are BGR crops or None.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AttendanceObserved:
    student_id: int
    session_id: int
    seen_at: float
    confidence: float


@dataclass
class FaceNeedsReview:
    session_id: int | None
    track_id: int
    candidate_student_id: int | None
    score: float
    created_at: float
    image: np.ndarray | None = field(default=None, repr=False)


@dataclass
class ActivitySegment:
    session_id: int | None
    track_id: int
    student_id: int | None
    activity: str
    confidence: float
    started_at: float
    ended_at: float


@dataclass
class AlertRaised:
    session_id: int | None
    track_id: int | None
    student_id: int | None
    alert_type: str
    priority: str
    reasons: list[str]
    created_at: float
    image: np.ndarray | None = field(default=None, repr=False)
    seat: str | None = None            # exam seat, when seats are configured


@dataclass
class ZoneCrossed:
    session_id: int | None
    zone_name: str
    event_type: str
    track_id: int
    student_id: int | None
    created_at: float


PipelineEvent = AttendanceObserved | FaceNeedsReview | ActivitySegment | AlertRaised | ZoneCrossed
