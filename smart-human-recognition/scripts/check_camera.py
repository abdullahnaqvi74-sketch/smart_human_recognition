"""Phase 1-2 check: open the webcam from Python and measure FPS and CPU use.

    python scripts/check_camera.py
    python scripts/check_camera.py --source 1 --seconds 20
    python scripts/check_camera.py --list      # which camera numbers work (0-4)

Press q to stop early.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from shr.camera.capture import Camera, CameraError, probe_cameras  # noqa: E402
from shr.config import load_settings  # noqa: E402
from shr.utils.timing import FpsMeter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", help="camera index or video file (default: from settings.yaml)")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--no-window", action="store_true", help="measure without showing a window")
    parser.add_argument("--list", action="store_true", help="try camera numbers 0-4 and list the working ones")
    args = parser.parse_args()

    settings = load_settings()
    if args.list:
        print("Trying camera numbers 0-4 one at a time...")
        print("(OpenCV may print long WARN lines for numbers with no camera. They are harmless. To hide them,\n"
              " run: $env:OPENCV_LOG_LEVEL='SILENT'; python scripts/check_camera.py --list)")
        probes = probe_cameras(settings.camera)
        for p in probes:
            size = f"{p.resolution[0]}x{p.resolution[1]}" if p.ok else ""
            print(f"  [{'ok' if p.ok else '--'}] camera {p.index}: {p.message} {size}".rstrip())
        working = [p.index for p in probes if p.ok]
        print(f"Set camera: source in config/settings.yaml to one of {working}." if working else
              "[!] No working camera. Close Teams/Zoom/the Camera app and check camera privacy settings.")
        return 0 if working else 1
    try:
        import psutil
        psutil.cpu_percent(None)
    except ImportError:
        psutil = None

    cam = Camera(settings.camera, source=args.source)
    try:
        cam.open()
    except CameraError as exc:
        print(f"[!] {exc}")
        return 1

    meter, frames, cpu = FpsMeter(), 0, []
    start = time.time()
    shape = None
    try:
        while time.time() - start < args.seconds:
            frame = cam.read()
            if frame is None:
                print("[!] No frame received.")
                break
            frames += 1
            shape = frame.shape
            fps = meter.tick()
            if psutil and frames % 15 == 0:
                cpu.append(psutil.cpu_percent(None))
            if not args.no_window:
                cv2.putText(frame, f"FPS {fps:.1f}  (q to quit)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (117, 122, 11), 2)
                cv2.imshow("Camera check", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    elapsed = max(time.time() - start, 1e-3)
    print("\n=== Camera check ===")
    print(f"Source:       {cam.source!r}")
    print(f"Resolution:   {shape[1]}x{shape[0]}" if shape else "Resolution:   -")
    print(f"Frames:       {frames} in {elapsed:.1f} s  ->  {frames / elapsed:.1f} FPS")
    if cpu:
        print(f"CPU use:      {sum(cpu) / len(cpu):.0f}% average")
    if frames:
        print("[ok] Phase 1 done: the webcam opens from Python. Record this baseline FPS in your report.")
    return 0 if frames else 1


if __name__ == "__main__":
    sys.exit(main())
