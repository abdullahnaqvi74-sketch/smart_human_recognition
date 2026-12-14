"""Audit log: every admin change is recorded with who, what and when."""

from __future__ import annotations

import json

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from shr.db import AuditLog, Database, User


def record_audit(s: Session, user_id: int | None, action: str, entity: str, entity_id=None, details=None) -> None:
    s.add(AuditLog(
        user_id=user_id,
        action=action,
        entity=entity,
        entity_id=None if entity_id is None else str(entity_id),
        details=None if details is None else json.dumps(details, default=str),
    ))


class AuditService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def log(self, user_id: int | None, action: str, entity: str, entity_id=None, details=None) -> None:
        """Record a change that is not stored in the database itself (e.g. saving the seat layout file)."""
        with self.db.session() as s:
            record_audit(s, user_id, action, entity, entity_id, details)

    def dataframe(self, limit: int = 1000) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.execute(
                select(AuditLog, User.username).outerjoin(User, AuditLog.user_id == User.id)
                .order_by(AuditLog.id.desc()).limit(limit)
            ).all()
            return pd.DataFrame([
                {"time": a.created_at, "user": u or "system", "action": a.action, "entity": a.entity,
                 "entity_id": a.entity_id, "details": a.details}
                for a, u in rows
            ], columns=["time", "user", "action", "entity", "entity_id", "details"])
