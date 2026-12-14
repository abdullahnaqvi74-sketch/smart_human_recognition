"""Optional: train an LSTM activity model (only if Random Forest / SVM are not good enough).

    python scripts/train_activity_lstm.py --epochs 40
    # then set  models.activity_classifier: models/activity_lstm.pt  in config/settings.yaml

A GPU helps: run this in the Colab notebook (notebooks/01_train_activity_colab.ipynb).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.activity.lstm import train_lstm  # noqa: E402
from shr.config import load_settings, resolve_path  # noqa: E402
from shr.utils.logging import setup_logging  # noqa: E402


def main() -> int:
    a = load_settings().activity
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/activity/raw")
    parser.add_argument("--out", default="models/activity_lstm.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging("INFO")
    try:
        summary = train_lstm(resolve_path(args.data), resolve_path(args.out), window_size=a.window_size,
                             stride=a.stride, sample_rate_hz=a.sample_rate_hz, min_visibility=a.min_visibility,
                             max_missing_ratio=a.max_missing_ratio, epochs=args.epochs, hidden=args.hidden,
                             layers=args.layers, lr=args.lr, seed=args.seed)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"[!] {exc}")
        return 1
    m = summary["metrics"]
    print(f"\nLSTM test: accuracy {m['accuracy']:.3f}, macro F1 {m['macro_f1']:.3f} "
          f"(validation macro F1 {m['val_macro_f1']:.3f}, {summary['n_windows']} windows)")
    print(f"Saved: {summary['out_path']}")
    print("Compare with the Random Forest result before switching models.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
