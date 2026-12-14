"""Run the full pipeline in a desktop window - the fastest way to test and demo.

    python scripts/run_live.py
    python scripts/run_live.py --session-id 3          # record attendance for open session 3
    python scripts/run_live.py --source clip.mp4 --record out.mp4
    python scripts/run_live.py --no-face --no-alerts    # test one module at a time

Keys: q / Esc = quit, s = save a screenshot to reports/screenshots/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from shr.camera.capture import Camera, CameraError  # noqa: E402
from shr.config import load_settings  # noqa: E402
from shr.pipeline.factory import LiveSession  # noqa: E402
from shr.pipeline.overlay import draw_result  # noqa: E402
from shr.pipeline.pipeline import PipelineOptions  # noqa: E402
from shr.services import Services  # noqa: E402
from shr.utils.logging import setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="settings file (default config/settings.yaml)")
    p.add_argument("--source", help="camera index, video file or RTSP URL")
    p.add_argument("--session-id", type=int, help="open attendance session to record into")
    for module in ("face", "pose", "activity", "objects", "zones", "alerts"):
        p.add_argument(f"--no-{module}", action="store_true", help=f"switch off {module}")
    p.add_argument("--record", help="save the annotated video to this .mp4 file")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--headless", action="store_true", help="no window; print stats (for benchmarking)")
    p.add_argument("--debug", action="store_true", help="show stage timings and head yaw/pitch")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(args.config)
    if args.debug:
        settings.processing.debug_overlay = True
    setup_logging(settings.log_level)
    services = Services(settings)

    if args.session_id is not None:
        s = services.attendance.get_session(args.session_id)
        if s is None or s["status"] != "open":
            print(f"[!] Session {args.session_id} is not open - attendance will not be recorded.")

    options = PipelineOptions(face=not args.no_face, pose=not args.no_pose, activity=not args.no_activity,
                              objects=not args.no_objects, zones=not args.no_zones, alerts=not args.no_alerts)
    cam = Camera(settings.camera, source=args.source)
    writer = None
    with LiveSession(settings, services, options, session_id=args.session_id) as live:
        for w in live.warnings:
            print(f"[!] {w}")
        try:
            cam.open()
        except CameraError as exc:
            print(f"[!] {exc}")
            return 1
        try:
            while True:
                frame = cam.read()
                if frame is None:
                    print("No more frames.")
                    break
                result = live.process(frame)
                out = draw_result(frame, result, settings)
                if args.record:
                    if writer is None:
                        h, w = out.shape[:2]
                        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 min(cam.fps, 30.0), (w, h))
                    writer.write(out)
                if args.headless:
                    if result.frame_index % 30 == 0:
                        t = " ".join(f"{k}={v:.0f}ms" for k, v in result.timings.items())
                        print(f"frame {result.frame_index:5d} fps {result.fps:5.1f} people {len(result.tracks)} {t}")
                else:
                    cv2.imshow("Smart Human Recognition (q to quit)", out)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("s"):
                        folder = ROOT / "reports" / "screenshots"
                        folder.mkdir(parents=True, exist_ok=True)
                        path = folder / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                        cv2.imwrite(str(path), out)
                        print(f"Saved {path}")
                if args.max_frames and result.frame_index + 1 >= args.max_frames:
                    break
        finally:
            cam.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
    print(f"Events saved: {live.writer.written} (dropped {live.writer.dropped}, errors {live.writer.errors})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
