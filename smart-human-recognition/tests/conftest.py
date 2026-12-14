"""Shared test fixtures. Tests never touch your real database or .env."""

import sys
from pathlib import Path

import numpy as np
import pytest
from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("SHR_TEMPLATE_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("SHR_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    from shr.config import load_settings

    s = load_settings()
    s.privacy.snapshot_dir = str(tmp_path / "snapshots")
    s.exam.seats = []                                   # never depend on the local seat layout file
    s.exam.seats_file = str(tmp_path / "seats.yaml")
    return s


@pytest.fixture
def services(settings):
    from shr.services import Services

    sv = Services(settings)
    yield sv
    sv.db.engine.dispose()


@pytest.fixture
def admin_id(services):
    return services.users.create("admin", "password123", "admin")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
