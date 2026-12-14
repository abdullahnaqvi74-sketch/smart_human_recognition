"""Make SYNTHETIC activity recordings to test the training code before you collect real data.

    python scripts/make_synthetic_activity_data.py
    python scripts/train_activity.py --data data/activity/synthetic --out models/activity_synthetic.joblib

The scores will look perfect because the data is fake and simple.
Never report them, and never use the synthetic model in a demo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.activity.synthetic import make_synthetic_recordings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/activity/synthetic")
    parser.add_argument("--participants", type=int, default=6)
    parser.add_argument("--clips", type=int, default=3, help="clips per activity per participant")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths = make_synthetic_recordings(ROOT / args.out, args.participants, args.clips, args.seed)
    print(f"[ok] Wrote {len(paths)} synthetic recordings to {args.out}")
    print(f"Next: python scripts/train_activity.py --data {args.out} --out models/activity_synthetic.joblib")
    return 0


if __name__ == "__main__":
    sys.exit(main())
