"""Students, consent and encrypted face templates."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence

import numpy as np
from sqlalchemy import delete, func, select, update

from shr.db import (
    ActivityLog,
    Alert,
    AttendanceRecord,
    AuditLog,
    Database,
    FaceTemplate,
    Student,
    ZoneEvent,
)
from shr.db.models import now_local
from shr.security.crypto import TemplateCipher
from shr.services.audit import record_audit

log = logging.getLogger(__name__)

# Personal details that older audit entries may hold. A full deletion removes them from that student's
# earlier entries; the rest of each entry (who, what, when) stays, so the trail is still complete.
PERSONAL_AUDIT_KEYS = ("code", "student_code", "name", "full_name")


class StudentService:
    def __init__(self, db: Database, cipher_provider: Callable[[], TemplateCipher]) -> None:
        self.db = db
        self._cipher = cipher_provider

    def create(self, student_code: str, full_name: str, group_name: str | None = None, *, consent_given: bool,
               consent_version: str, actor_id: int | None = None) -> int:
        if not consent_given:
            raise ValueError("Informed consent must be confirmed before a student is enrolled.")
        consent_version = (consent_version or "").strip()
        if not consent_version:
            raise ValueError("Record which version of the consent form the student agreed to "
                             "(privacy.consent_version in config/settings.yaml).")
        code, name = student_code.strip(), full_name.strip()
        if not code or not name:
            raise ValueError("Student code and full name are required.")
        with self.db.session() as s:
            if s.scalar(select(Student.id).where(Student.student_code == code)) is not None:
                raise ValueError(f"A student with code {code} already exists.")
            st = Student(student_code=code, full_name=name, group_name=(group_name or "").strip() or None,
                         consent_given=True, consent_version=consent_version, consent_recorded_at=now_local(),
                         consent_recorded_by=actor_id)
            s.add(st)
            s.flush()
            # The student number (entity id) identifies the record; the code and name are not copied into
            # the audit log, so a later full deletion really removes them.
            record_audit(s, actor_id, "create_student", "student", st.id, {"consent_version": consent_version})
            return st.id

    def list(self, include_inactive: bool = False) -> list[dict]:
        with self.db.session() as s:
            counts = dict(s.execute(
                select(FaceTemplate.student_id, func.count(FaceTemplate.id)).group_by(FaceTemplate.student_id)
            ).all())
            q = select(Student).order_by(Student.full_name)
            if not include_inactive:
                q = q.where(Student.active.is_(True))
            return [
                {"id": st.id, "student_code": st.student_code, "full_name": st.full_name, "group": st.group_name,
                 "active": st.active, "consent_given": st.consent_given, "consent_version": st.consent_version,
                 "consent_recorded_at": st.consent_recorded_at, "templates": int(counts.get(st.id, 0))}
                for st in s.scalars(q)
            ]

    def names(self) -> dict[int, str]:
        with self.db.session() as s:
            return {i: n for i, n in s.execute(select(Student.id, Student.full_name)).all()}

    def groups(self) -> list[str]:
        with self.db.session() as s:
            return sorted(g for g in s.scalars(select(Student.group_name).distinct()) if g)

    def add_templates(self, student_id: int, embeddings: Sequence[np.ndarray], model_name: str,
                      qualities: Sequence[float] | None = None, actor_id: int | None = None) -> int:
        cipher = self._cipher()
        qualities = list(qualities) if qualities is not None else [None] * len(embeddings)
        with self.db.session() as s:
            st = s.get(Student, student_id)
            if st is None or not st.active or not st.consent_given:
                raise ValueError("Student not found, inactive, or without recorded consent.")
            for emb, q in zip(embeddings, qualities, strict=True):
                s.add(FaceTemplate(student_id=student_id, embedding=cipher.encrypt(emb), model_name=model_name,
                                   quality=None if q is None else float(q)))
            record_audit(s, actor_id, "add_face_templates", "student", student_id,
                         {"count": len(embeddings), "model": model_name})
        return len(embeddings)

    def delete_templates(self, student_id: int, actor_id: int | None = None) -> int:
        """Delete a student's biometric data (right to erasure). Attendance history is kept."""
        with self.db.session() as s:
            n = s.execute(delete(FaceTemplate).where(FaceTemplate.student_id == student_id)).rowcount or 0
            record_audit(s, actor_id, "delete_biometric_data", "student", student_id, {"templates_deleted": n})
            return int(n)

    def update_details(self, student_id: int, *, student_code: str, full_name: str, group_name: str | None,
                       actor_id: int) -> list[str]:
        """Change a student's code, name or group. Returns the fields that changed ([] = nothing to save).

        Consent is not editable here: it records what the student signed. The audit entry lists WHICH
        fields changed, not the old or new values, so personal details do not pile up in the log.
        """
        code, name = (student_code or "").strip(), (full_name or "").strip()
        group = (group_name or "").strip() or None
        if not code or not name:
            raise ValueError("Student code and full name are required.")
        with self.db.session() as s:
            st = s.get(Student, student_id)
            if st is None:
                raise ValueError("Student not found. Refresh the page.")
            if code != st.student_code and s.scalar(
                    select(Student.id).where(Student.student_code == code, Student.id != student_id)) is not None:
                raise ValueError(f"Another student already has the code {code}.")
            changed = [field for field, old, new in (("student_code", st.student_code, code),
                                                     ("full_name", st.full_name, name),
                                                     ("group", st.group_name, group)) if old != new]
            if not changed:
                return []
            st.student_code, st.full_name, st.group_name = code, name, group
            record_audit(s, actor_id, "edit_student", "student", student_id, {"changed": changed})
            return changed

    def erasure_preview(self, student_id: int) -> dict[str, int]:
        """How much data `delete_student` would remove or unlink, so the admin can see it first."""
        with self.db.session() as s:
            def count(model, col) -> int:
                return int(s.scalar(select(func.count()).select_from(model).where(col == student_id)) or 0)

            return {"face_templates": count(FaceTemplate, FaceTemplate.student_id),
                    "attendance_records": count(AttendanceRecord, AttendanceRecord.student_id),
                    "review_items": count(Alert, Alert.student_id) + count(Alert, Alert.candidate_student_id),
                    "activity_segments": count(ActivityLog, ActivityLog.student_id),
                    "zone_events": count(ZoneEvent, ZoneEvent.student_id)}

    def delete_student(self, student_id: int, reason: str, confirm_code: str, actor_id: int) -> dict[str, int]:
        """Erase a student completely (right to erasure), in ONE transaction.

        Deleted: the student, their face templates and their attendance records.
        Unlinked (kept, but no longer point to the person): review items, activity segments and zone
        events, which become "unidentified". The audit log keeps who did it, when and why, plus the
        counts, but not the student's name or code, because that would undo the erasure.
        """
        reason = (reason or "").strip()
        if len(reason) < 5:
            raise ValueError("Write a reason (for example: consent withdrawn, or added by mistake).")
        with self.db.session() as s:
            st = s.get(Student, student_id)
            if st is None:
                raise ValueError("Student not found. Refresh the page.")
            if (confirm_code or "").strip() != st.student_code:
                raise ValueError("Type the student code exactly to confirm.")
            result = {
                "face_templates": s.execute(delete(FaceTemplate).where(FaceTemplate.student_id == student_id))
                .rowcount or 0,
                "attendance_records": s.execute(delete(AttendanceRecord)
                                                .where(AttendanceRecord.student_id == student_id)).rowcount or 0,
                "review_items_unlinked": (s.execute(update(Alert).where(Alert.student_id == student_id)
                                                    .values(student_id=None)).rowcount or 0)
                + (s.execute(update(Alert).where(Alert.candidate_student_id == student_id)
                             .values(candidate_student_id=None)).rowcount or 0),
                "activity_segments_unlinked": s.execute(update(ActivityLog).where(ActivityLog.student_id == student_id)
                                                        .values(student_id=None)).rowcount or 0,
                "zone_events_unlinked": s.execute(update(ZoneEvent).where(ZoneEvent.student_id == student_id)
                                                  .values(student_id=None)).rowcount or 0,
            }
            s.delete(st)
            result = {k: int(v) for k, v in result.items()}
            result["earlier_audit_entries_redacted"] = self._redact_audit(s, student_id)
            record_audit(s, actor_id, "delete_student", "student", student_id, {"reason": reason, **result})
        return result

    @staticmethod
    def _redact_audit(s, student_id: int) -> int:
        """Remove personal details from this student's earlier audit entries. Returns how many changed."""
        changed = 0
        rows = s.scalars(select(AuditLog).where(AuditLog.entity == "student",
                                                AuditLog.entity_id == str(student_id))).all()
        for row in rows:
            try:
                details = json.loads(row.details) if row.details else None
            except ValueError:
                continue
            if not isinstance(details, dict) or not any(k in details for k in PERSONAL_AUDIT_KEYS):
                continue
            for k in PERSONAL_AUDIT_KEYS:
                if k in details:
                    details[k] = "[erased]"
            row.details = json.dumps(details, default=str)
            changed += 1
        return changed

    def set_active(self, student_id: int, active: bool, actor_id: int | None = None) -> None:
        with self.db.session() as s:
            st = s.get(Student, student_id)
            if st is None:
                raise ValueError("Student not found.")
            st.active = active
            record_audit(s, actor_id, "activate_student" if active else "deactivate_student", "student", student_id)

    def gallery_templates(self, model_name: str | None = None) -> list[tuple[int, str, np.ndarray]]:
        """Decrypted templates of active, consenting students, for the live face gallery."""
        with self.db.session() as s:
            q = (select(FaceTemplate, Student.full_name).join(Student, FaceTemplate.student_id == Student.id)
                 .where(Student.active.is_(True), Student.consent_given.is_(True)))
            if model_name:
                q = q.where(FaceTemplate.model_name == model_name)
            rows = s.execute(q).all()
        if not rows:
            return []
        cipher = self._cipher()
        out = []
        for tpl, name in rows:
            try:
                out.append((tpl.student_id, name, cipher.decrypt(tpl.embedding)))
            except ValueError as exc:
                log.warning("Skipping template %s: %s", tpl.id, exc)
        return out
