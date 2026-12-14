"""Background database writer.

The video loop puts events on a queue and carries on immediately. This
thread saves them to the database and writes snapshot images, so slow disk
or database access never makes the video stutter ("writes that never block
the video loop").
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from datetime import datetime
from pathlib import Path

import cv2

from shr.config import relative_to_root
from shr.pipeline.events import (
    ActivitySegment,
    AlertRaised,
    AttendanceObserved,
    FaceNeedsReview,
    PipelineEvent,
    ZoneCrossed,
)

log = logging.getLogger(__name__)


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts).replace(microsecond=0)


class EventWriter:
    def __init__(self, services, snapshot_dir: Path | None, max_queue: int = 2000) -> None:
        self.services = services
        self.snapshot_dir = snapshot_dir
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="db-writer", daemon=True)
        self.written = 0
        self.dropped = 0
        self.errors = 0

    def start(self) -> EventWriter:
        self._thread.start()
        return self

    def submit(self, event: PipelineEvent) -> bool:
        try:
            self._q.put_nowait(event)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def stop(self, timeout: float = 10.0) -> None:
        """Write everything still queued, then stop."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    @property
    def pending(self) -> int:
        return self._q.qsize()

    def _run(self) -> None:
        while True:
            if self._stop.is_set() and self._q.empty():
                break
            try:
                ev = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.handle(ev)
                self.written += 1
            except Exception:
                self.errors += 1
                log.exception("Failed to write %s", type(ev).__name__)
            finally:
                self._q.task_done()

    def _save_image(self, image) -> str | None:
        if image is None or self.snapshot_dir is None or getattr(image, "size", 0) == 0:
            return None
        folder = self.snapshot_dir / datetime.now().strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid.uuid4().hex}.jpg"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            return None
        return relative_to_root(path)

    def handle(self, ev: PipelineEvent) -> None:
        sv = self.services
        if isinstance(ev, AttendanceObserved):
            status = sv.attendance.mark_observed(ev.student_id, ev.session_id, _dt(ev.seen_at), ev.confidence)
            if status:
                log.info("Attendance: student %s marked %s", ev.student_id, status)
        elif isinstance(ev, FaceNeedsReview):
            sv.alerts.create(
                alert_type="face_needs_review", priority="low",
                reasons=[f"Face similarity {ev.score:.2f} is not high enough for an automatic match."],
                session_id=ev.session_id, track_id=ev.track_id, candidate_student_id=ev.candidate_student_id,
                score=ev.score, snapshot_path=self._save_image(ev.image), created_at=_dt(ev.created_at))
        elif isinstance(ev, AlertRaised):
            sv.alerts.create(alert_type=ev.alert_type, priority=ev.priority, reasons=ev.reasons,
                             session_id=ev.session_id, track_id=ev.track_id, student_id=ev.student_id,
                             snapshot_path=self._save_image(ev.image), created_at=_dt(ev.created_at),
                             seat=ev.seat)
        elif isinstance(ev, ActivitySegment):
            sv.activity.log_segment(track_id=ev.track_id, activity=ev.activity, confidence=ev.confidence,
                                    started_at=_dt(ev.started_at), ended_at=_dt(ev.ended_at),
                                    session_id=ev.session_id, student_id=ev.student_id)
        elif isinstance(ev, ZoneCrossed):
            sv.zones.log(zone_name=ev.zone_name, event_type=ev.event_type, track_id=ev.track_id,
                         session_id=ev.session_id, student_id=ev.student_id, created_at=_dt(ev.created_at))
        else:
            log.warning("Unknown event type %s", type(ev).__name__)
