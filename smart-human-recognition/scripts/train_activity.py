"""Train the activity classifier (Random Forest vs SVM) and save the best one.

    python scripts/train_activity.py
    python scripts/train_activity.py --data data/activity/raw --out models/activity_classifier.joblib

Outputs:
    models/activity_classifier.joblib     the model + its settings (window, sample rate)
    reports/activity/activity_report.json precision, recall, F1, confusion matrices
    reports/activity/*.png                confusion matrices and feature importance

Runs on a laptop CPU in seconds to minutes. Use the Colab notebook for big datasets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.activity.train import MODEL_CHOICES, train_activity_model  # noqa: E402
from shr.config import load_settings, resolve_path  # noqa: E402
from shr.utils.logging import setup_logging  # noqa: E402


def main() -> int:
    s = load_settings()
    a = s.activity
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/activity/raw")
    parser.add_argument("--out", default=s.models.activity_classifier)
    parser.add_argument("--reports", default="reports/activity")
    parser.add_argument("--window", type=int, default=a.window_size)
    parser.add_argument("--stride", type=int, default=a.stride)
    parser.add_argument("--rate", type=float, default=a.sample_rate_hz)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=list(MODEL_CHOICES))
    parser.add_argument("--refit-all", action="store_true",
                        help="after evaluation, retrain the best model on ALL data before saving")
    args = parser.parse_args()
    setup_logging("INFO")

    try:
        summary = train_activity_model(
            resolve_path(args.data), resolve_path(args.out), window_size=args.window, stride=args.stride,
            sample_rate_hz=args.rate, min_visibility=a.min_visibility, max_missing_ratio=a.max_missing_ratio,
            test_size=args.test_size, seed=args.seed, refit_all=args.refit_all,
            reports_dir=resolve_path(args.reports), models=tuple(args.models))
    except (FileNotFoundError, ValueError) as exc:
        print(f"[!] {exc}")
        return 1

    print("\n=== Activity model ===")
    print(f"Recordings {summary['n_recordings']}, windows {summary['n_windows']} "
          f"(train {summary['n_train']}, test {summary['n_test']}, skipped {summary['skipped_windows']})")
    print(f"Split by {summary['split_by']}; test group(s): {summary['test_groups']}")
    for name, r in summary["results"].items():
        flag = "  <- best" if name == summary["best_model"] else ""
        print(f"  {name:14s} accuracy {r['accuracy']:.3f}   macro F1 {r['macro_f1']:.3f}{flag}")
    print(f"Saved: {summary['out_path']}")
    print(f"Reports: {args.reports}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
