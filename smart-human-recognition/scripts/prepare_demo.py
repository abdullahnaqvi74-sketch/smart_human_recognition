"""Prepare the online demo database before the dashboard starts (deployment phase).

Render runs this on every start:
    python scripts/prepare_demo.py && streamlit run app/main.py ...

It creates any missing tables in the database named by SHR_DATABASE_URL, then fills it with fictional
demo data the first time (see shr/demo_data.py). It only runs with SHR_DEMO_MODE=1, so it can never
touch the real database on the laptop. Passwords come from environment variables, never from the code:
    SHR_DEMO_ADMIN_PASSWORD   password for the "admin" account
    SHR_DEMO_GUEST_PASSWORD   password for "demo_reviewer" and "demo_viewer"
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.config import get_settings  # noqa: E402
from shr.demo_data import seed_demo  # noqa: E402
from shr.services import Services  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    if not settings.demo_mode:
        print("[!] SHR_DEMO_MODE is not set. This script is only for the online demo.")
        return 1
    services = Services(settings)
    services.db.create_all()
    print("[ok] Database tables ready")
    counts = seed_demo(settings, services,
                       admin_password=os.getenv("SHR_DEMO_ADMIN_PASSWORD", ""),
                       guest_password=os.getenv("SHR_DEMO_GUEST_PASSWORD", ""))
    print(f"[ok] Demo data: {counts}" if any(counts.values()) else "[ok] Demo data already present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
