"""Delete monitoring data older than the retention period (review items, snapshots, activity, zone events).

    python scripts/purge_old_data.py --user alice              # run by hand: alice is recorded in the audit log
    python scripts/purge_old_data.py --days 30 --yes --user alice
    python scripts/purge_old_data.py --yes                     # scheduled run: recorded as "system"

You can schedule this daily with Windows Task Scheduler or cron. Every run is written to the audit log
with who ran it (--user, which must be an active admin account) or "system" for unattended runs.
Attendance records and the audit log are not deleted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shr.config import load_settings  # noqa: E402
from shr.services import Services  # noqa: E402


def main() -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=settings.privacy.retention_days)
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    parser.add_argument("--user", help="admin username to record in the audit log (omit for scheduled runs)")
    args = parser.parse_args()

    services = Services(settings)
    actor_id = None
    if args.user:
        try:
            actor_id = services.users.active_admin_id(args.user)
        except ValueError as exc:
            print(f"[!] {exc}")
            return 1

    who = args.user or "system (unattended run)"
    if not args.yes and input(f"Delete monitoring data older than {args.days} days, as {who}? [y/N] ").lower() != "y":
        print("Cancelled.")
        return 0
    try:
        result = services.retention.purge(args.days, actor_id, source="purge_old_data.py")
    except ValueError as exc:
        print(f"[!] {exc}")
        return 1
    print("[ok] Deleted: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in result.items()))
    print(f"[ok] Recorded in the audit log as {who}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
