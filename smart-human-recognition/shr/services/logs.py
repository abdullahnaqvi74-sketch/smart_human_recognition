"""Activity segments and zone events."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import select

from shr.db import ActivityLog, Database, Student, ZoneEvent
from shr.db.models import now_local


class ActivityService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def log_segment(self, *, track_id: int, activity: str, confidence: float, started_at: datetime,
                    ended_at: datetime, session_id: int | None = None, student_id: int | None = None) -> None:
        with self.db.session() as s:
            s.add(ActivityLog(track_id=track_id, activity=activity, confidence=float(confidence),
                              started_at=started_at, ended_at=ended_at, session_id=session_id, student_id=student_id))

    def dataframe(self, start: datetime | None = None, end: datetime | None = None,
                  session_id: int | None = None) -> pd.DataFrame:
        cols = ["id", "session_id", "track_id", "student_id", "person", "activity", "confidence", "started_at",
                "ended_at", "seconds"]
        with self.db.session() as s:
            q = (select(ActivityLog, Student.full_name).outerjoin(Student, ActivityLog.student_id == Student.id)
                 .order_by(ActivityLog.started_at))
            if start is not None:
                q = q.where(ActivityLog.started_at >= start)
            if end is not None:
                q = q.where(ActivityLog.started_at < end)
            if session_id is not None:
                q = q.where(ActivityLog.session_id == session_id)
            data = [{"id": a.id, "session_id": a.session_id, "track_id": a.track_id, "student_id": a.student_id,
                     "person": name or f"person #{a.track_id}", "activity": a.activity,
                     "confidence": round(a.confidence, 3), "started_at": a.started_at, "ended_at": a.ended_at,
                     "seconds": max(0.0, (a.ended_at - a.started_at).total_seconds())}
                    for a, name in s.execute(q).all()]
        return pd.DataFrame(data, columns=cols)


class ZoneService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def log(self, *, zone_name: str, event_type: str, track_id: int, session_id: int | None = None,
            student_id: int | None = None, created_at: datetime | None = None) -> None:
        with self.db.session() as s:
            s.add(ZoneEvent(zone_name=zone_name, event_type=event_type, track_id=track_id, session_id=session_id,
                            student_id=student_id, created_at=created_at or now_local()))

    def dataframe(self, start: datetime | None = None, end: datetime | None = None,
                  session_id: int | None = None) -> pd.DataFrame:
        cols = ["id", "created_at", "zone", "event", "track_id", "person", "session_id"]
        with self.db.session() as s:
            q = (select(ZoneEvent, Student.full_name).outerjoin(Student, ZoneEvent.student_id == Student.id)
                 .order_by(ZoneEvent.created_at.desc()))
            if start is not None:
                q = q.where(ZoneEvent.created_at >= start)
            if end is not None:
                q = q.where(ZoneEvent.created_at < end)
            if session_id is not None:
                q = q.where(ZoneEvent.session_id == session_id)
            data = [{"id": z.id, "created_at": z.created_at, "zone": z.zone_name, "event": z.event_type,
                     "track_id": z.track_id, "person": name or f"person #{z.track_id}", "session_id": z.session_id}
                    for z, name in s.execute(q).all()]
        return pd.DataFrame(data, columns=cols)
