"""Download the pretrained model files into models/.

    python scripts/download_models.py               # everything (pose: lite)
    python scripts/download_models.py --pose full   # more accurate, slower pose model
    python scripts/download_models.py --only face_detector face_recognizer

Licences: check each model's licence before sharing or deploying your project
(YOLO from Ultralytics is AGPL-3.0; the OpenCV Zoo and MediaPipe models have their own terms).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")

MODELS = {
    "person_detector": ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
                        "models/yolo11n.pt"),
    "face_detector": ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
                      "face_detection_yunet_2023mar.onnx", "models/face_detection_yunet_2023mar.onnx"),
    "face_recognizer": ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
                        "face_recognition_sface_2021dec.onnx", "models/face_recognition_sface_2021dec.onnx"),
    "pose_landmarker": (None, None),  # filled in from --pose
}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(blocks * block_size, total)
            print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, progress)
    print()
    head = tmp.read_bytes()[:200]
    if tmp.stat().st_size < 10_000 or head.startswith(b"version https://git-lfs") or head.lstrip().startswith(b"<"):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("downloaded file is not a model (network filter or Git LFS pointer). "
                           "Download it in a browser from the URL above and put it in models/.")
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose", choices=["lite", "full", "heavy"], default="lite")
    parser.add_argument("--only", nargs="+", choices=list(MODELS))
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()

    MODELS["pose_landmarker"] = (POSE_URL.format(v=args.pose), f"models/pose_landmarker_{args.pose}.task")
    failed = []
    for name in args.only or list(MODELS):
        url, rel = MODELS[name]
        dest = ROOT / rel
        if dest.exists() and not args.force:
            print(f"[ok] {name}: {rel} already present")
            continue
        print(f"[..] {name}: {url}")
        try:
            download(url, dest)
            print(f"[ok] saved {rel}")
        except Exception as exc:  # keep going with the other models
            print(f"[!] {name} failed: {exc}")
            failed.append(name)
    if args.pose != "lite":
        print(f"\nRemember to set  models.pose_landmarker: models/pose_landmarker_{args.pose}.task  "
              "in config/settings.yaml")
    if failed:
        print(f"\nSome downloads failed: {failed}")
        return 1
    print("\nAll models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
