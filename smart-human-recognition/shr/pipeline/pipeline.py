"""The live processing pipeline (Phase 11 joins every module here).

For each camera frame:

    1. detect + track people (and watched objects)          -> shr.tracking
    2. every Nth frame: detect faces, match, confirm identity -> shr.face
    3. pose for each person at activity.sample_rate_hz        -> shr.pose
    4. classify activity over a sliding window                -> shr.activity
    5. attach objects (e.g. phones) to the nearest person
    6. zone crossings                                         -> shr.zones
    7. review alerts                                          -> shr.alerts
    8. send events to the database writer (never blocks the video loop)

Every module can be switched off with PipelineOptions, and a module whose model
file is missing is switched off with a warning instead of crashing, so you can
build and test one module at a time.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from shr.alerts.body_pose import hand_raised, hands_hidden, lean_side
from shr.alerts.engine import AlertEngine
from shr.alerts.head_pose import estimate_head_orientation
from shr.config import Settings
from shr.face.gallery import FaceGallery
from shr.face.identity import IdentityResolver
from shr.pipeline.events import (
    ActivitySegment,
    AlertRaised,
    AttendanceObserved,
    FaceNeedsReview,
    PipelineEvent,
    ZoneCrossed,
)
from shr.pipeline.state import TrackState
from shr.pose import landmarks as L
from shr.utils.geometry import bbox_area, bbox_center, crop_with_padding, expand_bbox, point_in_bbox
from shr.utils.timing import FpsMeter, StageTimer
from shr.zones.monitor import ZoneMonitor
from shr.zones.seats import SeatMonitor, seat_reason

log = logging.getLogger(__name__)


@dataclass
class PipelineOptions:
    face: bool = True
    pose: bool = True
    activity: bool = True
    objects: bool = True
    zones: bool = True
    alerts: bool = True


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    tracks: list[TrackState]
    objects: list
    fps: float
    timings: dict[str, float]
    events: list
    session_id: int | None
    zones: list = field(default_factory=list)
    seats: list = field(default_factory=list)      # SeatState objects, for drawing


class Pipeline:
    def __init__(self, settings: Settings, options: PipelineOptions | None = None, session_id: int | None = None,
                 sink: Callable[[PipelineEvent], object] | None = None,
                 gallery_templates: Iterable[tuple[int, str, np.ndarray]] | None = None, *,
                 tracker=None, face_detector=None, embedder=None, pose_estimator=None,
                 activity_classifier=None) -> None:
        self.settings = settings
        self.options = dataclasses.replace(options or PipelineOptions())
        self.session_id = session_id
        self.sink = sink
        self.warnings: list[str] = []

        if tracker is None:
            from shr.tracking.detector import PersonObjectTracker
            tracker = PersonObjectTracker(settings)
        self.tracker = tracker

        # ---- faces
        self.face_detector, self.embedder = face_detector, embedder
        if self.options.face and (self.face_detector is None or self.embedder is None):
            self._build_face()
        self.options.face = self.options.face and self.face_detector is not None and self.embedder is not None
        fs = settings.face
        self.gallery = FaceGallery(fs.match_threshold, fs.review_threshold, fs.min_margin)
        self.gallery.load(gallery_templates or [])
        if self.options.face and len(self.gallery) == 0:
            self.warnings.append("No enrolled faces yet - everyone will show as Unknown. Enrol students first.")
        self.identity = IdentityResolver(fs.confirmations_required, fs.confirmation_window_s, fs.reverify_every_s)

        # ---- activity (needs pose)
        self.activity_model = activity_classifier
        if self.options.activity and self.activity_model is None:
            self._build_activity()
        self.options.activity = self.options.activity and self.activity_model is not None

        # ---- pose (needed for the skeleton, activity and head orientation)
        self.pose = pose_estimator
        need_pose = self.options.pose or self.options.activity or self.options.alerts
        if need_pose and self.pose is None:
            self._build_pose()
        if self.pose is None:
            self.options.pose = False
            self.options.activity = False

        a = settings.activity
        model = self.activity_model if self.options.activity else None
        self.window_size = model.window_size if model else a.window_size
        self.stride = model.stride if model else a.stride
        self.sample_rate = model.sample_rate_hz if model else a.sample_rate_hz

        self.zones = ZoneMonitor(settings.zones) if self.options.zones and settings.zones else None
        ex = settings.exam
        self.seats = (SeatMonitor(ex.seats, ex.seat_claim_seconds, ex.seat_empty_min_seconds,
                                  settings.alerts.gap_tolerance_seconds)
                      if self.options.zones and ex.seats else None)
        self.alert_engine = AlertEngine(settings.alerts) if self.options.alerts and settings.alerts.enabled else None

        self.tracks: dict[int, TrackState] = {}
        self.frame_index = 0
        self.recent_events: deque = deque(maxlen=100)
        self._fps = FpsMeter()

    # ------------------------------------------------------------------ building parts
    def _build_face(self) -> None:
        try:
            from shr.face.detector import FaceDetector
            from shr.face.embedder import FaceEmbedder
            fs = self.settings.face
            self.face_detector = FaceDetector(self.settings.model_path("face_detector"), fs.detect_score_threshold)
            self.embedder = FaceEmbedder(self.settings.model_path("face_recognizer"))
        except Exception as exc:  # missing or broken model file: keep running without faces
            self.face_detector = self.embedder = None
            self.warnings.append(f"Face recognition is off: {exc}")

    def _build_pose(self) -> None:
        try:
            from shr.pose.estimator import PoseEstimator
            self.pose = PoseEstimator(self.settings.model_path("pose_landmarker"))
        except Exception as exc:  # missing or broken model file: keep running without pose
            self.pose = None
            self.warnings.append(f"Pose estimation is off: {exc}")

    def _build_activity(self) -> None:
        try:
            from shr.activity.classifier import ActivityClassifier
            self.activity_model = ActivityClassifier.load(self.settings.model_path("activity_classifier"))
        except Exception as exc:  # missing or incompatible model: keep running without activity
            self.activity_model = None
            self.warnings.append(f"Activity recognition is off: {exc}")

    def reload_gallery(self, templates: Iterable[tuple[int, str, np.ndarray]]) -> None:
        """Use newly enrolled faces without restarting."""
        self.gallery.load(templates)

    # ------------------------------------------------------------------ main loop
    def process(self, frame: np.ndarray, now: float | None = None) -> FrameResult:
        now = time.time() if now is None else now
        timer = StageTimer()
        events: list[PipelineEvent] = []
        h, w = frame.shape[:2]

        with timer("detect"):
            persons, objects = self.tracker.update(frame)
        if not self.options.objects:
            objects = []
        active = self._update_tracks(persons, now, events)

        if self.options.face and self.frame_index % self.settings.processing.face_every_n_frames == 0:
            with timer("face"):
                self._update_faces(frame, active, now, events)
        if self.pose is not None:
            with timer("pose"):
                self._update_pose(frame, active, now)
        if self.options.activity:
            with timer("activity"):
                self._update_activity(active, now, events)
        self._assign_objects(objects, active)
        if self.zones is not None:
            with timer("zones"):
                self._update_zones(active, w, h, now, events)
        if self.seats is not None:
            with timer("seats"):
                self._update_seats(active, w, h, now, events)
        if self.alert_engine is not None:
            with timer("alerts"):
                self._update_proximity(active)
                self._update_alerts(frame, active, now, events)

        for ev in events:
            self._emit(ev)
        result = FrameResult(self.frame_index, now, active, objects, self._fps.tick(), timer.timings, events,
                             self.session_id, self.settings.zones if self.zones is not None else [],
                             self.seats.states() if self.seats is not None else [])
        self.frame_index += 1
        return result

    # ------------------------------------------------------------------ steps
    def _new_track(self, det, now: float) -> TrackState:
        a = self.settings.activity
        return TrackState(track_id=int(det.track_id), bbox=det.bbox, conf=det.conf, first_seen=now, last_seen=now,
                          window_size=self.window_size, smoothing=a.smoothing, min_confidence=a.min_confidence)

    def _update_tracks(self, persons, now: float, events: list) -> list[TrackState]:
        seen: list[int] = []
        for det in persons:
            tid = int(det.track_id)
            t = self.tracks.get(tid)
            if t is None:
                t = self.tracks[tid] = self._new_track(det, now)
            t.bbox, t.conf, t.last_seen = det.bbox, det.conf, now
            seen.append(tid)
        timeout = self.settings.processing.track_timeout_s
        for tid in [k for k, t in self.tracks.items() if k not in seen and now - t.last_seen > timeout]:
            self._finish_track(self.tracks.pop(tid), now, events)
        return [self.tracks[tid] for tid in sorted(set(seen))]

    def _finish_track(self, t: TrackState, now: float, events: list) -> None:
        self._close_activity(t, t.last_seen, events)
        if self.zones is not None:
            self.zones.forget(t.track_id)
        if self.alert_engine is not None:
            self.alert_engine.forget(t.track_id)

    def _update_faces(self, frame: np.ndarray, active: list[TrackState], now: float, events: list) -> None:
        fs = self.settings.face
        faces = [f for f in self.face_detector.detect(frame) if f.size >= fs.min_face_size]
        for t in active:
            t.face = None
        for f in faces:  # give each face to the person whose box (upper part) contains it
            cx, cy = f.center
            owners = [t for t in active
                      if point_in_bbox((cx, cy), t.bbox) and cy <= t.bbox[1] + 0.6 * (t.bbox[3] - t.bbox[1])]
            if not owners:
                continue
            owner = min(owners, key=lambda t: bbox_area(t.bbox))
            if owner.face is None or f.score > owner.face.score:
                owner.face = f
        for t in active:
            if t.face is None or not self.identity.needs_check(t.identity, now):
                continue
            decision = self.gallery.match(self.embedder.embed(frame, t.face))
            upd = self.identity.observe(t.identity, decision, now)
            sid = t.identity.student_id
            t.student_name = self.gallery.names.get(sid) if sid is not None else None
            if upd.newly_confirmed and self.session_id is not None:
                events.append(AttendanceObserved(sid, self.session_id, now, decision.score))
            if upd.review_needed:
                events.append(FaceNeedsReview(self.session_id, t.track_id, decision.student_id, decision.score, now,
                                              image=self._snapshot(frame, t.face.bbox, 0.4)))
            if upd.conflict:
                events.append(AlertRaised(
                    self.session_id, t.track_id, None, "identity_conflict", "medium",
                    ["This person was matched to one student and later repeatedly to another. Please check who it is."],
                    now, image=self._snapshot(frame, t.face.bbox, 0.4)))

    def _update_pose(self, frame: np.ndarray, active: list[TrackState], now: float) -> None:
        interval = 1.0 / max(self.sample_rate, 1e-3)
        due = sorted((t for t in active if now - t.last_pose_time >= interval * 0.9),
                     key=lambda t: bbox_area(t.bbox), reverse=True)
        a = self.settings.alerts
        for t in due[: self.settings.processing.max_pose_people]:
            lm = self.pose.estimate(frame, t.bbox)
            t.last_pose_time = now
            t.landmarks = lm
            t.pose_times.append(now)
            t.pose_landmarks.append(lm)
            t.samples_since_prediction += 1
            t.head = estimate_head_orientation(lm, a.yaw_threshold, a.pitch_down_threshold) if lm is not None else None
            t.hand_raised, t.lean, t.hands_hidden = hand_raised(lm), lean_side(lm), hands_hidden(lm)

    def _update_activity(self, active: list[TrackState], now: float, events: list) -> None:
        for t in active:
            if len(t.pose_landmarks) < self.window_size or t.samples_since_prediction < self.stride:
                continue
            t.samples_since_prediction = 0
            pred = self.activity_model.predict(list(t.pose_landmarks), list(t.pose_times))
            label, conf = t.smoother.update(*(pred if pred is not None else ("uncertain", 0.0)))
            if label != t.activity:
                self._close_activity(t, now, events)
                t.activity, t.activity_since = label, now
            t.activity_conf = conf

    def _close_activity(self, t: TrackState, end: float, events: list) -> None:
        if t.activity and t.activity != "uncertain" and t.activity_since is not None and end > t.activity_since:
            events.append(ActivitySegment(self.session_id, t.track_id, t.student_id, t.activity, t.activity_conf,
                                          t.activity_since, end))

    @staticmethod
    def _hand_distance(t: TrackState, point: tuple[float, float]) -> float:
        lm = t.landmarks
        if lm is not None:
            wrists = [lm[i, :2] for i in (L.LEFT_WRIST, L.RIGHT_WRIST) if lm[i, 3] >= 0.5]
            if wrists:
                return float(min(np.linalg.norm(np.asarray(point) - w) for w in wrists))
        cx, cy = bbox_center(t.bbox)
        return float(np.hypot(point[0] - cx, point[1] - cy))

    def _assign_objects(self, objects, active: list[TrackState]) -> None:
        watched = {c.lower() for c in self.settings.detection.object_classes}
        for t in active:
            t.objects, t.watched_object = [], None
        for obj in objects:
            c = bbox_center(obj.bbox)
            owners = [t for t in active if point_in_bbox(c, expand_bbox(t.bbox, 0.1))]
            if not owners:
                continue
            owner = min(owners, key=lambda t: self._hand_distance(t, c))
            owner.objects.append(obj)
            if obj.class_name.lower() in watched and (owner.watched_object is None
                                                      or obj.conf > owner.watched_object.conf):
                owner.watched_object = obj

    def _update_zones(self, active: list[TrackState], w: int, h: int, now: float, events: list) -> None:
        for t in active:
            fx, fy = t.foot_point
            for z in self.zones.update(t.track_id, (fx / w, fy / h), now):
                events.append(ZoneCrossed(self.session_id, z.zone_name, z.event_type, t.track_id, t.student_id, now))
            t.restricted_zone = self.zones.restricted_zone_of(t.track_id)

    def _update_seats(self, active: list[TrackState], w: int, h: int, now: float, events: list) -> None:
        people = []
        for t in active:
            cx, cy = bbox_center(t.bbox)
            people.append((t.track_id, (cx / w, cy / h), t.student_id))
        where, notices = self.seats.update(people, now)
        for t in active:
            t.seat = where.get(t.track_id)
        if self.alert_engine is None:
            return  # review items are switched off; seats are still drawn
        for n in notices:
            events.append(AlertRaised(self.session_id, n.track_id, n.student_id, "seat_empty", "low",
                                      [seat_reason(n.seat, n.empty_seconds)], now, seat=n.seat))

    def _update_proximity(self, active: list[TrackState]) -> None:
        """Mark people whose box centres are very close to another person's.

        "Close" is measured against the average box width, so it works at any distance from the
        camera. It only compares boxes in the image: two people one behind the other can look close.
        """
        ratio = self.settings.alerts.close_person_ratio
        for t in active:
            t.close_person = False
        for i, a in enumerate(active):
            ca, wa = bbox_center(a.bbox), float(a.bbox[2] - a.bbox[0])
            for b in active[i + 1:]:
                cb, wb = bbox_center(b.bbox), float(b.bbox[2] - b.bbox[0])
                limit = ratio * max((wa + wb) / 2.0, 1.0)
                if float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) < limit:
                    a.close_person = b.close_person = True

    def _update_alerts(self, frame: np.ndarray, active: list[TrackState], now: float, events: list) -> None:
        for t in active:
            decision = self.alert_engine.evaluate(t, now)
            if decision is None:
                continue
            t.alert_priority, t.alert_until = decision.priority, now + 5.0
            events.append(AlertRaised(self.session_id, t.track_id, t.student_id, decision.alert_type,
                                      decision.priority, decision.reasons, now,
                                      image=self._snapshot(frame, t.bbox, 0.05), seat=t.seat))

    def _snapshot(self, frame: np.ndarray, bbox, pad: float) -> np.ndarray | None:
        if not self.settings.alerts.save_snapshots:
            return None
        crop, _ = crop_with_padding(frame, bbox, pad)
        return crop.copy() if crop.size else None

    def _emit(self, ev: PipelineEvent) -> None:
        self.recent_events.append(ev)
        if self.sink is not None:
            try:
                self.sink(ev)
            except Exception:  # the video loop must keep running
                log.exception("Could not hand event to the writer")

    # ------------------------------------------------------------------ shutdown
    def close(self) -> None:
        """Close open activity segments and release models."""
        now = time.time()
        events: list = []
        for t in list(self.tracks.values()):
            self._finish_track(t, now, events)
        self.tracks.clear()
        for ev in events:
            self._emit(ev)
        if self.pose is not None and hasattr(self.pose, "close"):
            self.pose.close()
