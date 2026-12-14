"""The review queue (Phase 9).

Every item is a prompt for an authorised person to look. A reviewer can:
  * dismiss it,
  * add a note (kept for the record), or
  * for face reviews, confirm who the person is (which can create an attendance record) or leave them unknown.
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import aliased

from shr.db import Alert, ClassSession, Database, Student
from shr.db.models import now_local
from shr.services.audit import record_audit

IDENTITY_TYPES = ("face_needs_review", "identity_conflict")
ALERT_STATUSES = ("pending", "dismissed", "noted", "resolved")


class AlertService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, *, alert_type: str, priority: str, reasons: list[str], session_id: int | None = None,
               track_id: int | None = None, student_id: int | None = None,
               candidate_student_id: int | None = None, score: float | None = None,
               snapshot_path: str | None = None, created_at: datetime | None = None, seat: str | None = None) -> int:
        with self.db.session() as s:
            a = Alert(alert_type=alert_type, priority=priority, reasons=json.dumps(reasons), session_id=session_id,
                      track_id=track_id, student_id=student_id, candidate_student_id=candidate_student_id,
                      score=score, snapshot_path=snapshot_path, seat=seat, created_at=created_at or now_local())
            s.add(a)
            s.flush()
            return a.id

    def _query(self, status: str | None, session_id: int | None, start=None, end=None, limit: int = 500):
        stu, cand = aliased(Student), aliased(Student)
        q = (select(Alert, stu.full_name, cand.full_name)
             .outerjoin(stu, Alert.student_id == stu.id)
             .outerjoin(cand, Alert.candidate_student_id == cand.id)
             .order_by(Alert.created_at.desc()).limit(limit))
        if status and status != "all":
            q = q.where(Alert.status == status)
        if session_id is not None:
            q = q.where(Alert.session_id == session_id)
        if start is not None:
            q = q.where(Alert.created_at >= start)
        if end is not None:
            q = q.where(Alert.created_at < end)
        return q

    def list(self, status: str | None = "pending", session_id: int | None = None, limit: int = 200) -> list[dict]:
        with self.db.session() as s:
            return [
                {"id": a.id, "created_at": a.created_at, "alert_type": a.alert_type, "priority": a.priority,
                 "reasons": json.loads(a.reasons or "[]"), "session_id": a.session_id, "track_id": a.track_id,
                 "student_id": a.student_id, "student": name, "candidate_student_id": a.candidate_student_id,
                 "candidate": cand_name, "score": a.score, "snapshot_path": a.snapshot_path, "seat": a.seat,
                 "status": a.status,
                 "reviewer_note": a.reviewer_note, "reviewed_at": a.reviewed_at}
                for a, name, cand_name in s.execute(self._query(status, session_id, limit=limit)).all()
            ]

    def pending_counts(self) -> dict[str, int]:
        with self.db.session() as s:
            rows = s.execute(select(Alert.priority, func.count(Alert.id)).where(Alert.status == "pending")
                             .group_by(Alert.priority)).all()
        return {p: int(n) for p, n in rows}

    def _review(self, alert_id: int, status: str, actor_id: int, note: str | None, action: str,
                extra: dict | None = None) -> None:
        with self.db.session() as s:
            a = s.get(Alert, alert_id)
            if a is None:
                raise ValueError("Review item not found.")
            self._apply_review(s, a, status, actor_id, note, action, extra)

    @staticmethod
    def _apply_review(s, a: Alert, status: str, actor_id: int, note: str | None, action: str,
                      extra: dict | None = None) -> None:
        a.status = status
        a.reviewer_id = actor_id
        a.reviewed_at = now_local()
        if note:
            a.reviewer_note = note.strip()
        if extra and "student_id" in extra:
            a.student_id = extra["student_id"]
        record_audit(s, actor_id, action, "alert", a.id, {"note": note, **(extra or {})})

    def dismiss(self, alert_id: int, actor_id: int, note: str | None = None) -> None:
        self._review(alert_id, "dismissed", actor_id, note, "dismiss_alert")

    def add_note(self, alert_id: int, note: str, actor_id: int) -> None:
        if not note or not note.strip():
            raise ValueError("Write a note first.")
        self._review(alert_id, "noted", actor_id, note, "note_alert")

    def resolve_identity(self, alert_id: int, student_id: int | None, actor_id: int, attendance,
                         note: str | None = None) -> str | None:
        """Confirm who a face-review item shows. If a session is attached, record attendance. Returns the status.

        The attendance correction and the review decision are saved in ONE transaction: either both are
        stored, or neither is.
        """
        with self.db.session() as s:
            a = s.get(Alert, alert_id)
            if a is None:
                raise ValueError("Review item not found.")
            status = None
            if student_id is not None and a.session_id is not None:
                c = s.get(ClassSession, a.session_id)
                if c is None:
                    raise ValueError("The session for this review item no longer exists.")
                status = attendance.status_at(c, a.created_at)
                attendance.apply_correction(s, a.session_id, student_id, status,
                                            f"Identity confirmed by reviewer from review item #{alert_id}", actor_id)
            self._apply_review(s, a, "resolved", actor_id,
                               note or ("Left as unknown" if student_id is None else None),
                               "resolve_identity", {"student_id": student_id})
        return status

    def session_dataframe(self, session_id: int) -> pd.DataFrame:
        """Every review item of one session, oldest first (used by the exam view and its report).

        `person` is the student's name and `student_code` their code when the face was CONFIRMED;
        otherwise both are empty and the page shows the temporary camera label (track ID) instead.
        """
        cols = ["id", "created_at", "alert_type", "priority", "status", "student_id", "person", "student_code",
                "track_id", "seat", "reasons", "reviewer_note", "reviewed_at"]
        with self.db.session() as s:
            rows = s.execute(
                select(Alert, Student.full_name, Student.student_code)
                .outerjoin(Student, Alert.student_id == Student.id)
                .where(Alert.session_id == session_id)
                .order_by(Alert.created_at, Alert.id)
            ).all()
            data = [{"id": a.id, "created_at": a.created_at, "alert_type": a.alert_type, "priority": a.priority,
                     "status": a.status, "student_id": a.student_id, "person": name, "student_code": code,
                     "track_id": a.track_id, "seat": a.seat, "reasons": json.loads(a.reasons or "[]"),
                     "reviewer_note": a.reviewer_note, "reviewed_at": a.reviewed_at}
                    for a, name, code in rows]
        return pd.DataFrame(data, columns=cols)

    def dataframe(self, start=None, end=None) -> pd.DataFrame:
        cols = ["id", "created_at", "alert_type", "priority", "status", "student", "reasons", "reviewer_note"]
        with self.db.session() as s:
            rows = s.execute(self._query("all", None, start, end, limit=100_000)).all()
            data = [{"id": a.id, "created_at": a.created_at, "alert_type": a.alert_type, "priority": a.priority,
                     "status": a.status, "student": name, "reasons": "; ".join(json.loads(a.reasons or "[]")),
                     "reviewer_note": a.reviewer_note} for a, name, _ in rows]
        return pd.DataFrame(data, columns=cols)
