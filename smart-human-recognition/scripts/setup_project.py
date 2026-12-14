"""One-time project setup (run this first).

    python scripts/setup_project.py

It creates the data folders, a .env file with a new encryption key, the
database tables, and (optionally) the first administrator account.
It never overwrites an existing key.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.config import load_settings  # noqa: E402
from shr.security.crypto import ENV_KEY, generate_key  # noqa: E402

FOLDERS = ["data", "data/activity/raw", "data/face_eval", "data/snapshots", "models", "reports"]


def ensure_env() -> None:
    env = ROOT / ".env"
    example = ROOT / ".env.example"
    text = env.read_text(encoding="utf-8") if env.exists() else (example.read_text(encoding="utf-8")
                                                                  if example.exists() else "")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith(f"{ENV_KEY}="):
            if line.split("=", 1)[1].strip():
                print(f"[ok] {ENV_KEY} already set in .env (kept as it is)")
                os.environ.setdefault(ENV_KEY, line.split("=", 1)[1].strip())
                return
            key = generate_key()
            lines[i] = f"{ENV_KEY}={key}"
            break
    else:
        key = generate_key()
        lines.append(f"{ENV_KEY}={key}")
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ[ENV_KEY] = key
    print(f"[ok] Wrote a new {ENV_KEY} to .env - keep this file private and back it up safely")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--admin-user", help="create this admin account without prompting")
    parser.add_argument("--admin-password", help="password for --admin-user (prefer the prompt)")
    parser.add_argument("--no-admin", action="store_true", help="do not create an admin account")
    args = parser.parse_args()

    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    print("[ok] Folders ready")
    ensure_env()

    from shr.services import Services

    settings = load_settings()
    services = Services(settings)
    print(f"[ok] Database ready: {settings.database_url}")

    if args.no_admin:
        pass
    elif services.users.count() > 0:
        print("[ok] Users already exist - no admin created")
    else:
        username = args.admin_user or input("Create the first admin. Username: ").strip()
        password = args.admin_password or getpass.getpass("Password (8+ characters): ")
        if not args.admin_password and getpass.getpass("Repeat password: ") != password:
            print("[!] Passwords do not match. Run the script again, or create the admin in the dashboard.")
            return 1
        try:
            services.users.create(username, password, "admin")
            print(f"[ok] Admin '{username}' created")
        except ValueError as exc:
            print(f"[!] {exc}")
            return 1

    print("\nNext steps:")
    print("  1. python scripts/download_models.py")
    print("  2. python scripts/check_camera.py")
    print("  3. streamlit run app/main.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
