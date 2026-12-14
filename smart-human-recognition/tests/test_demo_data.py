"""The online demo: fictional data only, never mixed into a real database, no face data."""

from datetime import datetime

import pytest

from shr.demo_data import DEMO_STUDENTS, seed_demo

NOW = datetime(2026, 12, 14, 15, 0, 0)


@pytest.fixture
def demo(settings, monkeypatch):
    monkeypatch.setenv("SHR_DEMO_MODE", "1")
    return settings


def test_seed_demo_refuses_without_demo_mode(settings, services):
    with pytest.raises(RuntimeError):
        seed_demo(settings, services, admin_password="password123", guest_password="password123", now=NOW)
    assert services.students.list(include_inactive=True) == []


def test_seed_demo_creates_fictional_people_without_face_templates(demo, services):
    counts = seed_demo(demo, services, admin_password="password123", guest_password="guestpass1", now=NOW)
    students = services.students.list(include_inactive=True)
    assert counts["students"] == len(DEMO_STUDENTS) == len(students)
    assert all(s["templates"] == 0 for s in students)
    assert services.students.gallery_templates() == []
    assert counts["sessions"] == 6
    assert services.alerts.pending_counts()
    assert {u["username"] for u in services.users.list()} == {"admin", "demo_reviewer", "demo_viewer"}


def test_seed_demo_runs_once(demo, services):
    seed_demo(demo, services, admin_password="password123", guest_password="guestpass1", now=NOW)
    again = seed_demo(demo, services, admin_password="password123", guest_password="guestpass1", now=NOW)
    assert not any(again.values())
    assert len(services.students.list(include_inactive=True)) == len(DEMO_STUDENTS)


def test_seed_demo_needs_real_passwords(demo, services):
    with pytest.raises(ValueError):
        seed_demo(demo, services, admin_password="", guest_password="", now=NOW)


def test_demo_mode_reads_environment(settings, monkeypatch):
    monkeypatch.delenv("SHR_DEMO_MODE", raising=False)
    assert settings.demo_mode is False
    monkeypatch.setenv("SHR_DEMO_MODE", "true")
    assert settings.demo_mode is True
