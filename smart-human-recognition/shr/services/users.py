"""Dashboard accounts and roles.

    viewer   - can see attendance, activity, zones and reports
    reviewer - can also run the live view, open/close sessions and work the review queue
    admin    - can also enrol faces, correct attendance, manage users and data retention
"""

from __future__ import annotations

import re

from sqlalchemy import func, select

from shr.db import Database, User
from shr.db.models import now_local
from shr.security.passwords import hash_password, verify_password
from shr.services.audit import record_audit

ROLES = ("viewer", "reviewer", "admin")
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
MIN_PASSWORD = 8


def _check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"Password must be at least {MIN_PASSWORD} characters.")


class UserService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def count(self) -> int:
        with self.db.session() as s:
            return int(s.scalar(select(func.count(User.id))) or 0)

    def create(self, username: str, password: str, role: str = "viewer", actor_id: int | None = None) -> int:
        username = username.strip()
        if not _USERNAME.match(username):
            raise ValueError("Username must be 3-64 characters: letters, numbers, dot, dash or underscore.")
        if role not in ROLES:
            raise ValueError(f"Role must be one of {ROLES}.")
        _check_password(password)
        with self.db.session() as s:
            if s.scalar(select(User.id).where(User.username == username)) is not None:
                raise ValueError("That username is already taken.")
            user = User(username=username, password_hash=hash_password(password), role=role)
            s.add(user)
            s.flush()
            record_audit(s, actor_id or user.id, "create_user", "user", user.id, {"username": username, "role": role})
            return user.id

    def authenticate(self, username: str, password: str) -> dict | None:
        with self.db.session() as s:
            user = s.scalar(select(User).where(User.username == username.strip()))
            if user is None or not user.active or not verify_password(password, user.password_hash):
                record_audit(s, user.id if user else None, "login_failed", "user", username.strip())
                return None
            user.last_login_at = now_local()
            record_audit(s, user.id, "login", "user", user.id)
            return {"id": user.id, "username": user.username, "role": user.role}

    def list(self) -> list[dict]:
        with self.db.session() as s:
            return [
                {"id": u.id, "username": u.username, "role": u.role, "active": u.active,
                 "created_at": u.created_at, "last_login_at": u.last_login_at}
                for u in s.scalars(select(User).order_by(User.username))
            ]

    def active_admin_id(self, username: str) -> int:
        """Id of an active admin account, for scripts that must record who ran them.

        Raises ValueError if the account does not exist, is inactive, or is not an admin.
        """
        with self.db.session() as s:
            user = s.scalar(select(User).where(User.username == username.strip()))
            if user is None or not user.active:
                raise ValueError(f"No active account called '{username.strip()}'.")
            if user.role != "admin":
                raise ValueError(f"'{user.username}' is a {user.role}; only an admin can do this.")
            return user.id

    @staticmethod
    def _active_admins(s) -> int:
        return int(s.scalar(select(func.count(User.id)).where(User.role == "admin", User.active.is_(True))) or 0)

    def set_role(self, user_id: int, role: str, actor_id: int) -> None:
        if role not in ROLES:
            raise ValueError(f"Role must be one of {ROLES}.")
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise ValueError("User not found.")
            if user.role == "admin" and role != "admin" and user.active and self._active_admins(s) <= 1:
                raise ValueError("You cannot remove the last active administrator.")
            old = user.role
            user.role = role
            record_audit(s, actor_id, "change_role", "user", user_id, {"from": old, "to": role})

    def set_active(self, user_id: int, active: bool, actor_id: int) -> None:
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise ValueError("User not found.")
            if not active and user.role == "admin" and user.active and self._active_admins(s) <= 1:
                raise ValueError("You cannot deactivate the last active administrator.")
            user.active = active
            record_audit(s, actor_id, "activate_user" if active else "deactivate_user", "user", user_id)

    def reset_password(self, user_id: int, new_password: str, actor_id: int) -> None:
        _check_password(new_password)
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise ValueError("User not found.")
            user.password_hash = hash_password(new_password)
            record_audit(s, actor_id, "reset_password", "user", user_id)
