"""Data retention: delete monitoring data older than the retention period.

Deleted: review items (and their snapshot images), activity segments, zone events.
Kept: attendance records and the audit log, which are official records with their
own retention rules set by your institution.

`delete_test_review_items` removes chosen DISMISSED review items early (e.g. items made while
testing the camera). It needs a reason and writes one audit entry listing what was deleted, so the
audit trail still shows that a deletion happened, by whom and why.
"""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

from sqlalchemy import delete, select

from shr.config import resolve_path
from shr.db import ActivityLog, Alert, Database, ZoneEvent
from shr.db.models import now_local
from shr.services.audit import record_audit

MIN_REASON_LENGTH = 5


class RetentionService:
    def __init__(self, db: Database, snapshot_dir: Path | None) -> None:
        self.db = db
        self.snapshot_dir = snapshot_dir

    def purge(self, days: int, actor_id: int | None = None, source: str = "dashboard") -> dict[str, int]:
        """Delete monitoring data older than `days`.

        `actor_id` is the admin who asked for it (None = an unattended, scheduled run). `source` says where
        the request came from, so the audit log can tell a dashboard purge from a scheduled script run.
        """
        if days < 1:
            raise ValueError("Retention must be at least one day.")
        cutoff = now_local() - timedelta(days=days)
        removed_files = 0
        with self.db.session() as s:
            paths = s.scalars(select(Alert.snapshot_path).where(Alert.created_at < cutoff,
                                                                 Alert.snapshot_path.is_not(None))).all()
            n_alerts = s.execute(delete(Alert).where(Alert.created_at < cutoff)).rowcount or 0
            n_activity = s.execute(delete(ActivityLog).where(ActivityLog.ended_at < cutoff)).rowcount or 0
            n_zones = s.execute(delete(ZoneEvent).where(ZoneEvent.created_at < cutoff)).rowcount or 0
            for p in paths:
                f = resolve_path(p)
                if f is not None and f.exists():
                    f.unlink()
                    removed_files += 1
            # Also remove stray snapshot files older than the cutoff.
            if self.snapshot_dir is not None and self.snapshot_dir.exists():
                limit = time.time() - days * 86400
                for f in self.snapshot_dir.rglob("*.jpg"):
                    if f.stat().st_mtime < limit:
                        f.unlink()
                        removed_files += 1
            result = {"review_items": int(n_alerts), "activity_segments": int(n_activity),
                      "zone_events": int(n_zones), "snapshot_files": removed_files}
            record_audit(s, actor_id, "purge_old_data", "retention", None,
                         {"days": days, "source": source, **result})
        return result

    def delete_test_review_items(self, alert_ids: list[int], reason: str, actor_id: int) -> dict[str, int]:
        """Permanently delete chosen dismissed review items and their snapshot images.

        Only items a reviewer has already DISMISSED can be deleted here: pending items still need a
        decision, and noted or resolved items record a decision that may matter later.
        """
        ids = sorted({int(i) for i in alert_ids})
        reason = (reason or "").strip()
        if not ids:
            raise ValueError("Choose at least one item to delete.")
        if len(reason) < MIN_REASON_LENGTH:
            raise ValueError("Write a reason (for example: test data from camera setup).")
        with self.db.session() as s:
            rows = s.execute(select(Alert.id, Alert.status, Alert.alert_type, Alert.snapshot_path)
                             .where(Alert.id.in_(ids))).all()
            found = {r.id: r for r in rows}
            missing = [i for i in ids if i not in found]
            if missing:
                raise ValueError(f"Review item #{missing[0]} no longer exists. Refresh the page.")
            not_dismissed = [i for i in ids if found[i].status != "dismissed"]
            if not_dismissed:
                raise ValueError(f"Only dismissed items can be deleted here; #{not_dismissed[0]} is "
                                 f"{found[not_dismissed[0]].status}.")
            paths = [r.snapshot_path for r in rows if r.snapshot_path]
            s.execute(delete(Alert).where(Alert.id.in_(ids)))
            record_audit(s, actor_id, "delete_test_review_items", "alert", None,
                         {"ids": ids, "count": len(ids), "reason": reason,
                          "types": sorted({r.alert_type for r in rows})})
        # Files go only after the rows are gone for good (the session above has committed).
        removed = 0
        root = self.snapshot_dir.resolve() if self.snapshot_dir is not None else None
        for p in paths:
            f = resolve_path(p)
            if f is None or not f.exists():
                continue
            if root is not None and root not in f.resolve().parents:
                continue  # never delete a file outside the snapshot folder
            f.unlink()
            removed += 1
        return {"review_items": len(ids), "snapshot_files": removed}
