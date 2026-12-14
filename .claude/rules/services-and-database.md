---
paths:
  - "smart-human-recognition/shr/services/**"
  - "smart-human-recognition/shr/db/**"
  - "smart-human-recognition/shr/security/**"
---

# Services and database rules

- `shr/services/` is the **only** code that touches the database. The dashboard, scripts and
  `EventWriter` all call `Services(settings).<service>.<method>()`. No SQLAlchemy in `app/` or `scripts/`.
- Open sessions with `with self.db.session() as s:`. It commits on success and rolls back on error.
  Do not call `commit()` yourself inside it.
- Human-initiated changes call `record_audit(s, user_id, action, entity, entity_id=None, details=None)`
  in the **same** session, so the change and its audit entry commit together.
- Who made a change: dashboard-only actions take a required, positional `actor_id: int` as the last data
  parameter (`correct`, `set_role`, `dismiss`, `add_note`, `resolve_identity`, ...). Actions that scripts or
  the writer may also call take `actor_id: int | None = None`, which is recorded as "system". Follow
  whichever form the existing service uses.
- When one user action changes rows owned by two services, do it in **one** transaction. Expose an
  `apply_*(s, ...)` method that works inside the caller's session, as `AttendanceService.apply_correction`
  does for `AlertService.resolve_identity`.
- Attendance corrections: a session that has not opened yet (`scheduled`) only accepts `excused`. Open and
  closed sessions accept any status.
- Scripts that change data record who ran them. They take `--user <admin>`, resolved with
  `UserService.active_admin_id()`. They pass a `source` (e.g. the script name) into the audit details, and
  record unattended runs as "system". `scripts/purge_old_data.py` is the reference.
- Return plain `dict`s, lists or `pandas.DataFrame`s. ORM objects never leave the session
  (`expire_on_commit=False` is a safety net, not an invitation).
- Raise `ValueError` with a clear message for invalid input or broken rules; the dashboard shows it to
  the user as written.
- Datetimes in the DB are naive local time (`now_local()`). Convert event Unix timestamps at the
  writer boundary.
- Schema changes: there are no migrations. `Base.metadata.create_all` only creates missing tables. A new
  column on an existing table needs a manual step for existing `data/shr.db` files. Tell the user, and keep
  new columns nullable or defaulted. The code must keep working on SQLite (WAL, `check_same_thread=False`)
  and MySQL.
- New tables holding monitoring or personal data must be covered by `RetentionService.purge`. Attendance
  records and the audit log are deliberately kept.
- Face templates: `StudentService` encrypts with the cipher provider before storing and decrypts only in
  `gallery_templates()`. Never add a method that returns or exports decrypted embeddings.
- Passwords: use `shr/security/passwords.py`; never store or log plaintext.
