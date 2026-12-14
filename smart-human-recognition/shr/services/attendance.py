"""Class sessions and attendance records (Phase 5).

Rules:
  * Attendance is only recorded while a session is OPEN.
  * The first confirmed face match creates the record (present, or late after
    scheduled start + late_after_minutes). The database allows only one record
    per student per session, so repeats are ignored.
  * Automatic records never overwrite a correction.
  * Closing a session marks everyone on the roster without a record as absent.
  * Corrections need a reason and are written to the audit log.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from shr.db import AttendanceRecord, ClassSession, Database, Student
from shr.db.models import now_local
from shr.services.audit import record_audit

STATUSES = ("present", "late", "absent", "excused")


def _session_dict(c: ClassSession) -> dict:
    return {"id": c.id, "name": c.name, "room": c.room, "group": c.group_name,
            "scheduled_start": c.scheduled_start, "scheduled_end": c.scheduled_end,
            "late_after_minutes": c.late_after_minutes, "status": c.status,
            "opened_at": c.opened_at, "closed_at": c.closed_at}


class AttendanceService:
    def __init__(self, db: Database, default_late_minutes: int = 10) -> None:
        self.db = db
        self.default_late_minutes = default_late_minutes

    # ------------------------------------------------------------------ sessions
    def create_session(self, name: str, start: datetime, end: datetime | None = None, room: str | None = None,
                       group_name: str | None = None, late_after_minutes: int | None = None,
                       actor_id: int | None = None) -> int:
        if not name.strip():
            raise ValueError("Session name is required.")
        if end is not None and end <= start:
            raise ValueError("The end time must be after the start time.")
        with self.db.session() as s:
            c = ClassSession(name=name.strip(), room=(room or "").strip() or None,
                             group_name=(group_name or "").strip() or None, scheduled_start=start,
                             scheduled_end=end, created_by=actor_id,
                             late_after_minutes=self.default_late_minutes if late_after_minutes is None
                             else int(late_after_minutes))
            s.add(c)
            s.flush()
            record_audit(s, actor_id, "create_session", "session", c.id, {"name": c.name, "start": start})
            return c.id

    def list_sessions(self, status: str | None = None, limit: int = 200) -> list[dict]:
        with self.db.session() as s:
            q = select(ClassSession).order_by(ClassSession.scheduled_start.desc()).limit(limit)
            if status:
                q = q.where(ClassSession.status == status)
            return [_session_dict(c) for c in s.scalars(q)]

    def open_sessions(self) -> list[dict]:
        return self.list_sessions(status="open")

    def get_session(self, session_id: int) -> dict | None:
        with self.db.session() as s:
            c = s.get(ClassSession, session_id)
            return _session_dict(c) if c else None

    def open_session(self, session_id: int, actor_id: int | None = None) -> None:
        with self.db.session() as s:
            c = s.get(ClassSession, session_id)
            if c is None:
                raise ValueError("Session not found.")
            if c.status != "scheduled":
                raise ValueError(f"Only scheduled sessions can be opened (this one is {c.status}).")
            c.status, c.opened_at = "open", now_local()
            record_audit(s, actor_id, "open_session", "session", session_id)

    def _roster(self, s, c: ClassSession) -> list[Student]:
        q = select(Student).where(Student.active.is_(True), Student.consent_given.is_(True))
        if c.group_name:
            q = q.where(Student.group_name == c.group_name)
        return list(s.scalars(q))

    def close_session(self, session_id: int, actor_id: int | None = None) -> int:
        """Close the session and mark roster students without a record as absent. Returns the absent count."""
        with self.db.session() as s:
            c = s.get(ClassSession, session_id)
            if c is None:
                raise ValueError("Session not found.")
            if c.status != "open":
                raise ValueError("Only open sessions can be closed.")
            seen = set(s.scalars(select(AttendanceRecord.student_id).where(AttendanceRecord.session_id == session_id)))
            absent = 0
            for st in self._roster(s, c):
                if st.id not in seen:
                    s.add(AttendanceRecord(student_id=st.id, session_id=session_id, status="absent",
                                           method="auto_absent"))
                    absent += 1
            c.status, c.closed_at = "closed", now_local()
            record_audit(s, actor_id, "close_session", "session", session_id, {"marked_absent": absent})
            return absent

    @staticmethod
    def status_at(c: ClassSession, when: datetime) -> str:
        """'late' or 'present' for someone first seen at `when` in session `c`."""
        return "late" if when > c.scheduled_start + timedelta(minutes=c.late_after_minutes) else "present"

    def status_for_time(self, session_id: int, when: datetime) -> str:
        with self.db.session() as s:
            c = s.get(ClassSession, session_id)
            if c is None:
                raise ValueError("Session not found.")
            return self.status_at(c, when)

    # ------------------------------------------------------------------ records
    def mark_observed(self, student_id: int, session_id: int, seen_at: datetime, confidence: float) -> str | None:
        """Create the record for a confirmed face match. Returns the status, or None if nothing was written."""
        try:
            with self.db.session() as s:
                c = s.get(ClassSession, session_id)
                if c is None or c.status != "open":
                    return None
                exists = s.scalar(select(AttendanceRecord.id).where(
                    AttendanceRecord.student_id == student_id, AttendanceRecord.session_id == session_id))
                if exists is not None:
                    return None
                late_cutoff = c.scheduled_start + timedelta(minutes=c.late_after_minutes)
                status = "late" if seen_at > late_cutoff else "present"
                s.add(AttendanceRecord(student_id=student_id, session_id=session_id, status=status, method="face",
                                       first_seen_at=seen_at, confidence=float(confidence)))
                return status
        except IntegrityError:  # another writer created it a moment earlier
            return None

    def correct(self, session_id: int, student_id: int, status: str, reason: str, actor_id: int) -> None:
        with self.db.session() as s:
            self.apply_correction(s, session_id, student_id, status, reason, actor_id)

    def apply_correction(self, s, session_id: int, student_id: int, status: str, reason: str,
                         actor_id: int) -> None:
        """Write a correction inside the caller's database session.

        Other services use this so that a correction and their own change commit together (or not at all).
        A session that has not opened yet only accepts 'excused' (e.g. a known absence agreed in advance).
        """
        if status not in STATUSES:
            raise ValueError(f"Status must be one of {STATUSES}.")
        if not reason or not reason.strip():
            raise ValueError("A reason is required for every correction.")
        c = s.get(ClassSession, session_id)
        if c is None or s.get(Student, student_id) is None:
            raise ValueError("Session or student not found.")
        if c.status == "scheduled" and status != "excused":
            raise ValueError("This session has not been opened yet. Before it opens, a student can only be "
                             "marked 'excused'.")
        rec = s.scalar(select(AttendanceRecord).where(
            AttendanceRecord.student_id == student_id, AttendanceRecord.session_id == session_id))
        before = None if rec is None else rec.status
        if rec is None:
            rec = AttendanceRecord(student_id=student_id, session_id=session_id, status=status, method="manual")
            s.add(rec)
        rec.status = status
        rec.corrected = True
        rec.correction_reason = reason.strip()
        rec.corrected_by = actor_id
        s.flush()
        record_audit(s, actor_id, "correct_attendance", "attendance", rec.id,
                     {"session_id": session_id, "student_id": student_id, "from": before, "to": status,
                      "reason": reason.strip()})

    def records(self, session_id: int) -> pd.DataFrame:
        cols = ["student_id", "student_code", "name", "group", "status", "method", "first_seen_at", "confidence",
                "corrected", "correction_reason"]
        with self.db.session() as s:
            c = s.get(ClassSession, session_id)
            if c is None:
                return pd.DataFrame(columns=cols)
            rows = s.execute(
                select(AttendanceRecord, Student).join(Student, AttendanceRecord.student_id == Student.id)
                .where(AttendanceRecord.session_id == session_id)
            ).all()
            data = [{"student_id": st.id, "student_code": st.student_code, "name": st.full_name,
                     "group": st.group_name, "status": r.status, "method": r.method, "first_seen_at": r.first_seen_at,
                     "confidence": None if r.confidence is None else round(r.confidence, 3),
                     "corrected": r.corrected, "correction_reason": r.correction_reason}
                    for r, st in rows]
            if c.status != "closed":
                seen = {d["student_id"] for d in data}
                for st in self._roster(s, c):
                    if st.id not in seen:
                        data.append({"student_id": st.id, "student_code": st.student_code, "name": st.full_name,
                                     "group": st.group_name, "status": "not seen yet", "method": None,
                                     "first_seen_at": None, "confidence": None, "corrected": False,
                                     "correction_reason": None})
        return pd.DataFrame(data, columns=cols).sort_values("name").reset_index(drop=True)

    def export_csv(self, session_id: int) -> bytes:
        return self.records(session_id).to_csv(index=False).encode("utf-8")

    def export_excel(self, session_id: int) -> bytes:
        buf = io.BytesIO()
        session = self.get_session(session_id) or {}
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            self.records(session_id).to_excel(xw, sheet_name="Attendance", index=False)
            pd.DataFrame([session]).to_excel(xw, sheet_name="Session", index=False)
        return buf.getvalue()
