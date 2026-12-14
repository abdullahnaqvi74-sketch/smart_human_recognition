"""Behaviour review engine (Phase 9).

It looks at OBSERVABLE indicators only, each with a minimum duration:
    object_visible        a watched object (e.g. phone) is with the person
    head_turned           head turned away from the front
    head_down             looking down
    unrecognised_person   face seen but not matched to an enrolled person
    restricted_zone       inside a restricted area
  posture indicators for exam invigilation (from pose, see body_pose.py):
    hand_raised           a hand held above the shoulder (usually a request for help)
    leaning               body leaning to one side
    hands_hidden          both hands out of the camera's view
    close_person          another person very close

Indicators are combined conservatively:
    1 indicator  -> low priority
    2 indicators -> medium priority
    3 or more    -> high priority   (a restricted zone counts double; a raised hand counts zero)

After an alert, the same person gets no new alert during the cooldown unless
the priority goes UP. Every alert goes to the review queue, where an
authorised person dismisses or annotates it. The engine never decides misconduct.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shr.alerts.body_pose import image_side
from shr.alerts.durations import DurationTracker
from shr.config import AlertSettings

PRIORITY_RANK = {"low": 1, "medium": 2, "high": 3}

# How much each indicator adds to the priority score (default 1).
# A restricted zone counts double. A raised hand counts zero: it is usually a request
# for help, so it is shown to the invigilator but never makes another indicator look worse.
WEIGHTS = {"restricted_zone": 2, "hand_raised": 0}


@dataclass
class Indicator:
    kind: str
    reason: str


@dataclass
class AlertDecision:
    track_id: int
    priority: str
    kinds: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def alert_type(self) -> str:
        return "+".join(self.kinds)


class AlertEngine:
    def __init__(self, settings: AlertSettings) -> None:
        self.s = settings
        self.durations = DurationTracker(settings.gap_tolerance_seconds)
        self._last: dict[int, tuple[float, int]] = {}

    def indicators(self, track, now: float) -> list[Indicator]:
        s, tid, out = self.s, track.track_id, []

        obj = track.watched_object
        d = self.durations.update((tid, "object"), obj is not None, now)
        if obj is not None and d >= s.object_min_seconds:
            out.append(Indicator("object_visible",
                                 f"{obj.class_name} visible with this person for {d:.0f} s (detector confidence {obj.conf:.2f})"))

        head = track.head.label if track.head is not None else "unknown"
        d = self.durations.update((tid, "turned"), head == "turned", now)
        if head == "turned" and d >= s.head_away_min_seconds:
            side = image_side(track.head.yaw)
            out.append(Indicator("head_turned",
                                 f"Head turned towards the {side} of the image for {d:.0f} s"))
        d = self.durations.update((tid, "down"), head == "down", now)
        if head == "down" and d >= s.head_down_min_seconds:
            out.append(Indicator("head_down", f"Looking down for {d:.0f} s"))

        ident = track.identity
        unrecognised = ident.face_checked and ident.status in ("unknown", "needs_review")
        d = self.durations.update((tid, "unknown"), unrecognised, now)
        if unrecognised and d >= s.unknown_person_min_seconds:
            out.append(Indicator("unrecognised_person", f"Face not matched to an enrolled person for {d:.0f} s"))

        zone = track.restricted_zone
        self.durations.update((tid, "zone"), zone is not None, now)
        if zone is not None:
            out.append(Indicator("restricted_zone", f"Inside restricted zone '{zone}'"))

        # ---- posture (exam mode). Default False/None keeps these quiet when pose is off.
        raised = bool(getattr(track, "hand_raised", False))
        d = self.durations.update((tid, "hand"), raised, now)
        if raised and d >= s.hand_raised_min_seconds:
            out.append(Indicator("hand_raised", f"Hand raised for {d:.0f} s"))

        lean = getattr(track, "lean", None)
        leaning = lean is not None and abs(lean) >= s.lean_threshold
        d = self.durations.update((tid, "lean"), leaning, now)
        if leaning and d >= s.lean_min_seconds:
            out.append(Indicator("leaning",
                                 f"Leaning towards the {image_side(lean)} of the image for {d:.0f} s"))

        hidden = bool(getattr(track, "hands_hidden", False))
        d = self.durations.update((tid, "hands"), hidden, now)
        if hidden and d >= s.hands_hidden_min_seconds:
            out.append(Indicator("hands_hidden", f"Both hands out of view for {d:.0f} s"))

        close = bool(getattr(track, "close_person", False))
        d = self.durations.update((tid, "close"), close, now)
        if close and d >= s.close_person_min_seconds:
            out.append(Indicator("close_person", f"Another person very close for {d:.0f} s"))
        return out

    def evaluate(self, track, now: float) -> AlertDecision | None:
        if not self.s.enabled:
            return None
        found = self.indicators(track, now)
        if not found:
            return None
        kinds = [i.kind for i in found]
        score = sum(WEIGHTS.get(k, 1) for k in kinds)
        priority = "high" if score >= 3 else "medium" if score == 2 else "low"
        rank = PRIORITY_RANK[priority]
        last = self._last.get(track.track_id)
        if last is not None and now - last[0] < self.s.cooldown_seconds and rank <= last[1]:
            return None
        self._last[track.track_id] = (now, rank)
        return AlertDecision(track.track_id, priority, kinds, [i.reason for i in found])

    def forget(self, track_id: int) -> None:
        self.durations.forget(track_id)
        self._last.pop(track_id, None)
