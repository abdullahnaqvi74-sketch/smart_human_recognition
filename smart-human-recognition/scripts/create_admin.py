"""Create a dashboard account from the command line.

    python scripts/create_admin.py --username alice --role admin
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shr.config import load_settings  # noqa: E402
from shr.services import Services  # noqa: E402
from shr.services.users import ROLES  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--username", required=True)
    parser.add_argument("--role", choices=ROLES, default="admin")
    args = parser.parse_args()
    password = getpass.getpass("Password (8+ characters): ")
    if getpass.getpass("Repeat password: ") != password:
        print("[!] Passwords do not match.")
        return 1
    try:
        Services(load_settings()).users.create(args.username, password, args.role)
    except ValueError as exc:
        print(f"[!] {exc}")
        return 1
    print(f"[ok] Created {args.username} ({args.role})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
