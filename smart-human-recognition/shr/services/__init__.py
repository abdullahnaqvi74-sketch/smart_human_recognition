"""The single service layer. The dashboard, scripts and database writer all go through `Services`."""

from __future__ import annotations

from shr.config import Settings, resolve_path
from shr.db import Database
from shr.security.crypto import TemplateCipher, get_cipher
from shr.services.alerts import AlertService
from shr.services.attendance import AttendanceService
from shr.services.audit import AuditService
from shr.services.logs import ActivityService, ZoneService
from shr.services.reports import ReportService
from shr.services.retention import RetentionService
from shr.services.students import StudentService
from shr.services.users import UserService


class Services:
    def __init__(self, settings: Settings, db: Database | None = None) -> None:
        self.settings = settings
        self.db = db or Database(settings.database_url)
        self.db.create_all()
        self._cipher: TemplateCipher | None = None
        self.audit = AuditService(self.db)
        self.users = UserService(self.db)
        self.students = StudentService(self.db, self.cipher)
        self.attendance = AttendanceService(self.db, settings.attendance.late_after_minutes)
        self.alerts = AlertService(self.db)
        self.activity = ActivityService(self.db)
        self.zones = ZoneService(self.db)
        self.reports = ReportService(self.db)
        self.retention = RetentionService(self.db, resolve_path(settings.privacy.snapshot_dir))

    def cipher(self) -> TemplateCipher:
        """Face-template cipher (raises MissingKeyError with instructions if .env has no key)."""
        if self._cipher is None:
            self._cipher = get_cipher()
        return self._cipher


__all__ = ["Services"]
