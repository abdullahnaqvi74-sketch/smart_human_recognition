"""Record labelled activity clips (Phase 7 data collection).

Only record people who have given consent. Use a participant code, not a name.

WEBCAM (one person in view):
    python scripts/collect_activity_data.py --participant P01
    keys 1-6   choose the activity (shown on screen)
    SPACE      start / stop recording a clip (aim for 5-15 seconds per clip)
    q          quit

VIDEO FILE (e.g. stair clips recorded on a phone; one activity per file):
    python scripts/collect_activity_data.py --participant P02 --source stairs_up_01.mp4 --label upstairs

Each clip is saved as a CSV of pose landmarks in data/activity/raw/.
No video or images are saved.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from shr.activity.dataset import save_recording  # noqa: E402
from shr.camera.capture import Camera, CameraError  # noqa: E402
from shr.config import load_settings, resolve_path  # noqa: E402
from shr.pipeline.overlay import TEAL, draw_skeleton, draw_text_block  # noqa: E402
from shr.pose.estimator import PoseEstimator  # noqa: E402

RED = (40, 40, 200)


def clip_path(out: Path, participant: str, session: str, label: str) -> Path:
    return out / f"{participant}_{session}_{label}_{time.strftime('%Y%m%d-%H%M%S')}.csv"


def from_video(pose: PoseEstimator, args, out: Path) -> int:
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[!] Cannot open {args.source}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times, lms, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            times.append(i / fps)
            lms.append(pose.estimate(frame))
        i += 1
    cap.release()
    found = sum(x is not None for x in lms)
    path = save_recording(clip_path(out, args.participant, args.session, args.label), args.participant,
                          args.session, args.label, times, lms)
    print(f"[ok] {len(times)} frames ({found} with a pose) -> {path}")
    return 0


def from_webcam(pose: PoseEstimator, args, out: Path, classes: list[str], settings) -> int:
    cam = Camera(settings.camera, source=args.source)
    try:
        cam.open()
    except CameraError as exc:
        print(f"[!] {exc}")
        return 1
    label = args.label or classes[0]
    recording, times, lms, started, saved = False, [], [], 0.0, 0
    keys = {ord(str(i + 1)): c for i, c in enumerate(classes[:9])}
    try:
        while True:
            frame = cam.read()
            if frame is None:
                break
            now = time.time()
            lm = pose.estimate(frame)
            if recording:
                times.append(now)
                lms.append(lm)
            if lm is not None:
                draw_skeleton(frame, lm, RED if recording else TEAL)
            menu = "  ".join(f"{i + 1}={c}" for i, c in enumerate(classes[:9]))
            lines = [f"Participant {args.participant}  session {args.session}  saved clips {saved}",
                     f"Activity: {label.upper()}   ({menu})",
                     f"REC {now - started:4.1f}s  - SPACE to stop" if recording else "SPACE = start recording, q = quit"]
            draw_text_block(frame, 8, 8, lines, RED if recording else TEAL, 0.55, above=False)
            cv2.imshow("Activity data collection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in keys and not recording:
                label = keys[key]
            if key == ord(" "):
                if not recording:
                    recording, times, lms, started = True, [], [], now
                else:
                    recording = False
                    if len(times) > 1 and times[-1] - times[0] >= 2.0:
                        path = save_recording(clip_path(out, args.participant, args.session, label),
                                              args.participant, args.session, label,
                                              [t - times[0] for t in times], lms)
                        saved += 1
                        print(f"[ok] saved {path.name} ({times[-1] - times[0]:.1f} s)")
                    else:
                        print("[!] Clip shorter than 2 seconds - not saved")
    finally:
        cam.release()
        cv2.destroyAllWindows()
    print(f"Saved {saved} clips to {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--participant", required=True, help="participant code, e.g. P01 (not a name)")
    parser.add_argument("--session", default="S1", help="recording session, e.g. S1, S2")
    parser.add_argument("--source", help="webcam index or a video file")
    parser.add_argument("--label", help="activity label (required for a video file)")
    parser.add_argument("--out", default="data/activity/raw")
    parser.add_argument("--every", type=int, default=1, help="video files: use every Nth frame")
    args = parser.parse_args()

    settings = load_settings()
    classes = settings.activity.classes
    if args.label and args.label not in classes:
        print(f"[!] Unknown label {args.label!r}. Use one of {classes} (or add it to settings.yaml).")
        return 1
    out = resolve_path(args.out)
    is_file = args.source is not None and Path(args.source).exists()
    if is_file and not args.label:
        print("[!] --label is required when reading a video file")
        return 1
    try:
        pose = PoseEstimator(settings.model_path("pose_landmarker"))
    except FileNotFoundError as exc:
        print(f"[!] {exc}")
        return 1
    with pose:
        return from_video(pose, args, out) if is_file else from_webcam(pose, args, out, classes, settings)


if __name__ == "__main__":
    sys.exit(main())
