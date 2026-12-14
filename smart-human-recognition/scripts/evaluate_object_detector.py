"""Phase 8: measure precision, recall and mAP of an object detector on a labelled dataset.

    python scripts/evaluate_object_detector.py --model models/yolo11n.pt --data data/datasets/phones/data.yaml
    python scripts/evaluate_object_detector.py --model models/phone_detector.pt --data data/datasets/phones/data.yaml --split test

The dataset must be in YOLO format (Roboflow can export this). See notebooks/02_finetune_phone_detector_colab.ipynb.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shr.config import resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="models/yolo11n.pt")
    parser.add_argument("--data", required=True, help="dataset YAML file")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default="reports/objects")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(resolve_path(args.model)))
    metrics = model.val(data=str(resolve_path(args.data)), split=args.split, imgsz=args.imgsz, plots=True,
                        project=str(resolve_path(args.out)), name="val", exist_ok=True)
    result = {"model": args.model, "data": args.data, "split": args.split,
              "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
              "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map)}
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "object_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== Object detector ===")
    for k in ("precision", "recall", "mAP50", "mAP50_95"):
        print(f"  {k:10s} {result[k]:.3f}")
    print(f"Saved {out}/object_metrics.json and plots in {out}/val/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
