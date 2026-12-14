"""Print a grid of exam seats to paste into config/settings.yaml (Phase 9, exam mode).

    python scripts/make_seat_grid.py --rows 3 --cols 4
    python scripts/make_seat_grid.py --rows 3 --cols 4 --area 0.05 0.30 0.95 0.95
    python scripts/make_seat_grid.py --rows 3 --cols 4 --save     # write config/seats.yaml directly

The dashboard does the same in Exam view -> Seat map -> Edit seat layout (admin).

The area is x1 y1 x2 y2 as fractions of the camera image (0 = left/top, 1 = right/bottom).
Rows are named A, B, C... from the top of the image, columns 1, 2, 3... from the left.
Without --save, paste the output under `exam:` in settings.yaml instead. Then run scripts/run_live.py and check that
each seat outline covers the middle of the person sitting there. Adjust single seats by hand.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.config import load_settings, write_seats_file  # noqa: E402
from shr.zones.seats import grid_seats  # noqa: E402


def to_yaml(seats) -> str:
    lines = ["  seats:"]
    for s in seats:
        pts = ", ".join(f"[{x:.3f}, {y:.3f}]" for x, y in s.points)
        lines += [f"    - name: {s.name}", f"      points: [{pts}]"]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("--area", type=float, nargs=4, default=(0.05, 0.25, 0.95, 0.95), metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--gap", type=float, default=0.1, help="share of each cell left empty between seats")
    p.add_argument("--save", action="store_true", help="write the seats to exam.seats_file (config/seats.yaml)")
    args = p.parse_args()
    try:
        seats = grid_seats(args.rows, args.cols, tuple(args.area), args.gap)
    except ValueError as exc:
        print(f"[!] {exc}")
        return 1
    if args.save:
        target = load_settings().exam.seats_file
        if not target:
            print("[!] exam.seats_file is empty in settings.yaml; paste the seats there instead.")
            return 1
        print(f"[ok] {len(seats)} seats saved to {write_seats_file(seats, target)}")
        return 0
    print(f"# {len(seats)} seats - paste under 'exam:' in config/settings.yaml")
    print(to_yaml(seats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
