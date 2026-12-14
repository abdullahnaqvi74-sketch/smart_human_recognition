"""Fictional demo data for the online demo deployment (deployment phase).

The cloud demo (Render dashboard + Supabase database) must never hold real people. This module fills an
empty database with made-up students, sessions, attendance, activity, zone events and review items, so
examiners can click through every page. It stores **no face templates**: the demo has no biometric data.

Everything goes through the Services facade, like any other change, so the audit log is filled too.
`seed_demo()` refuses to run unless `settings.demo_mode` is on, so it can never mix fake records into
the real database on the laptop.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta

from shr.config import Settings
from shr.services import Services

log = logging.getLogger(__name__)

# Participant codes and well-known historical names: clearly fictional in this setting.
DEMO_STUDENTS = [
    ("P01", "Ada Lovelace", "CS-A"), ("P02", "Alan Turing", "CS-A"), ("P03", "Grace Hopper", "CS-A"),
    ("P04", "Katherine Johnson", "CS-A"), ("P05", "Charles Babbage", "CS-A"), ("P06", "Hedy Lamarr", "CS-A"),
    ("P07", "Claude Shannon", "CS-B"), ("P08", "Margaret Hamilton", "CS-B"), ("P09", "John von Neumann", "CS-B"),
    ("P10", "Radia Perlman", "CS-B"), ("P11", "Tim Berners-Lee", "CS-B"), ("P12", "Barbara Liskov", "CS-B"),
]

# (alert_type, priority, reason, seat) for the demo exam. Reasons describe only what was observed.
DEMO_EXAM_ITEMS = [
    ("object_visible", "high", "Phone visible near the right hand for 9 s", "B2"),
    ("head_turned", "medium", "Head turned towards the left of the image for 12 s", "A3"),
    ("head_down", "medium", "Looking down for 16 s", "C1"),
    ("close_person", "medium", "Another person within arm's reach for 18 s", "B4"),
    ("hands_hidden", "low", "Hands out of view for 25 s", "A1"),
    ("leaning", "low", "Leaning to one side for 10 s", "C3"),
    ("seat_empty", "low", "Seat left empty for 4 min", "A4"),
    ("unrecognised_person", "medium", "Face not matched to any enrolled student for 6 s", None),
]

ACTIVITIES = ["sitting", "standing", "walking"]


def _users(services: Services, admin_password: str, guest_password: str) -> int:
    """Create the admin and two guest accounts. Returns the admin's id."""
    admin_id = services.users.create("admin", admin_password, "admin")
    services.users.create("demo_reviewer", guest_password, "reviewer", actor_id=admin_id)
    services.users.create("demo_viewer", guest_password, "viewer", actor_id=admin_id)
    return admin_id


def seed_demo(settings: Settings, services: Services, *, admin_password: str, guest_password: str,
              now: datetime | None = None, seed: int = 7) -> dict[str, int]:
    """Fill an empty demo database. Returns counts of what was created (all zero if it already had data)."""
    if not settings.demo_mode:
        raise RuntimeError("Demo data is only allowed when SHR_DEMO_MODE=1 (the online demo).")
    counts = {"users": 0, "students": 0, "sessions": 0, "review_items": 0}
    if services.users.count() == 0:
        if len(admin_password) < 8 or len(guest_password) < 8:
            raise ValueError("Demo passwords must have at least 8 characters.")
        _users(services, admin_password, guest_password)
        counts["users"] = 3
    if services.students.list(include_inactive=True):
        return counts  # already seeded: never add a second copy

    admin_id = next(u["id"] for u in services.users.list() if u["role"] == "admin")
    rng = random.Random(seed)
    now = (now or datetime.now()).replace(microsecond=0)
    version = settings.privacy.consent_version

    ids = [services.students.create(code, name, group, consent_given=True, consent_version=version,
                                    actor_id=admin_id) for code, name, group in DEMO_STUDENTS]
    counts["students"] = len(ids)

    zone_names = [z.name for z in settings.zones] or ["Main door"]
    track = 1
    # Five past lectures, one a day, then a past exam.
    for day in range(5, 0, -1):
        start = (now - timedelta(days=day)).replace(hour=9, minute=0, second=0)
        sid = services.attendance.create_session(f"Machine Learning lecture {6 - day}", start,
                                                 start + timedelta(hours=1), room="Lab 2", actor_id=admin_id)
        services.attendance.open_session(sid, admin_id)
        for stu in ids:
            roll = rng.random()
            if roll < 0.12:
                continue  # absent: close_session records it
            late = roll > 0.85
            seen = start + timedelta(minutes=rng.randint(12, 25) if late else rng.randint(0, 8))
            services.attendance.mark_observed(stu, sid, seen, round(rng.uniform(0.55, 0.8), 3))
            seg_start = seen
            for _ in range(3):
                seg_end = seg_start + timedelta(minutes=rng.randint(5, 15))
                services.activity.log_segment(track_id=track, activity=rng.choice(ACTIVITIES),
                                              confidence=round(rng.uniform(0.6, 0.95), 3), started_at=seg_start,
                                              ended_at=seg_end, session_id=sid, student_id=stu)
                seg_start = seg_end
            services.zones.log(zone_name=zone_names[0], event_type="entry", track_id=track, session_id=sid,
                               student_id=stu, created_at=seen - timedelta(seconds=20))
            track += 1
        services.attendance.close_session(sid, admin_id)
        counts["sessions"] += 1

    # One absence explained after the fact, as a person would do it.
    first = services.attendance.list_sessions()[-1]["id"]
    services.attendance.correct(first, ids[0], "excused", "Medical note received (demo)", admin_id)

    exam_start = (now - timedelta(hours=3)).replace(second=0)
    exam = services.attendance.create_session("Mid-term exam (demo)", exam_start,
                                              exam_start + timedelta(hours=2), room="Hall 1", actor_id=admin_id)
    services.attendance.open_session(exam, admin_id)
    for i, stu in enumerate(ids):
        services.attendance.mark_observed(stu, exam, exam_start + timedelta(minutes=i % 4), 0.7)
    for i, (kind, priority, reason, seat) in enumerate(DEMO_EXAM_ITEMS):
        aid = services.alerts.create(alert_type=kind, priority=priority, reasons=[reason], session_id=exam,
                                     track_id=100 + i, student_id=ids[i] if kind != "unrecognised_person" else None,
                                     created_at=exam_start + timedelta(minutes=10 + i * 9), seat=seat)
        counts["review_items"] += 1
        if i in (4, 5):  # two already checked by a person
            services.alerts.dismiss(aid, admin_id, "Checked on the recording: nothing needed (demo)")
    services.attendance.close_session(exam, admin_id)
    counts["sessions"] += 1
    log.info("Demo data created: %s", counts)
    return counts
