"""Read frames from a webcam, USB camera, video file or network stream (Phase 2).

For live cameras an optional background thread keeps reading, so `read()`
always returns the newest frame. Slow processing then drops old frames
instead of falling further and further behind.

Opening a camera can hang on Windows when another app (Teams, Zoom, another dashboard tab) holds it,
so `open()` gives up after `open_timeout` seconds with a clear message instead of freezing the caller.
With `backend: auto`, Windows tries DirectShow first: it usually opens a webcam in 1-2 s, where Media
Foundation can take 10 s or more.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from shr.config import CameraSettings

log = logging.getLogger(__name__)

_BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}

BUSY_HINT = ("Check that no other app (Teams, Zoom, the Windows Camera app, or another dashboard tab "
             "running Live view) is using the camera, try another index (0, 1, 2) in config/settings.yaml, "
             "and allow camera access in your OS privacy settings.")


def _open_capture(source, backend_name: str, is_device: bool) -> cv2.VideoCapture:
    """Create the VideoCapture. On Windows with 'auto', try DirectShow first and fall back to the default."""
    backend = _BACKENDS.get(backend_name) if is_device else None
    if backend is not None:
        return cv2.VideoCapture(source, backend)
    if is_device and backend_name == "auto" and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(source)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened."""


class Camera:
    """A camera or video source.

    Threaded live cameras use ONE background thread that opens the camera, sets it up and reads it.
    DirectShow on Windows only works when all three happen in the same thread, and a separate thread
    also lets `open()` give up after `open_timeout` seconds instead of hanging.
    """

    def __init__(self, settings: CameraSettings, source: int | str | None = None,
                 open_timeout: float = 15.0) -> None:
        self.settings = settings
        self.open_timeout = open_timeout
        src = settings.source if source is None or source == "" else source
        if isinstance(src, str) and src.strip().isdigit():
            src = int(src.strip())
        self.source = src
        self.is_device = isinstance(src, int)
        self.is_file = isinstance(src, str) and Path(src).exists()
        self._cap: cv2.VideoCapture | None = None      # only used from the thread that opened it
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._opened = False
        self._running = False
        self._abandoned = False
        self._ready = threading.Event()
        self._open_error: str | None = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._returned_id = 0
        self._failures = 0
        self._resolution = (0, 0)
        self._fps = 0.0

    # ------------------------------------------------------------------ open/close
    def _configure(self, cap: cv2.VideoCapture) -> None:
        """Ask for the configured size and rate, then remember what the camera actually gives."""
        if self.is_device:
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, self.settings.width),
                                (cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height),
                                (cv2.CAP_PROP_FPS, self.settings.fps), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                try:
                    cap.set(prop, value)
                except cv2.error:  # some drivers refuse a setting: keep the camera's own value
                    log.warning("Camera ignored setting %s=%s", prop, value)
        self._resolution = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if fps > 0 else 30.0

    def open(self) -> Camera:
        if self._opened:
            return self
        if self.settings.threaded and not self.is_file:
            self._open_threaded()
        else:
            cap = _open_capture(self.source, self.settings.backend, self.is_device)
            if not cap.isOpened():
                cap.release()
                raise CameraError(f"Could not open camera source {self.source!r}. {BUSY_HINT}")
            self._configure(cap)
            self._cap = cap
        self._opened = True
        log.info("Camera %r opened at %s", self.source, self._resolution)
        return self

    def _open_threaded(self) -> None:
        self._ready.clear()
        self._abandoned = False
        self._open_error = None
        self._thread = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self._thread.start()
        if not self._ready.wait(self.open_timeout):
            with self._lock:
                if not self._ready.is_set():
                    self._abandoned = True   # the thread frees the camera if it opens later
                    self._thread = None
                    raise CameraError(f"The camera did not respond within {self.open_timeout:.0f} s. {BUSY_HINT}")
        if self._open_error is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
            raise CameraError(self._open_error)

    def _run(self) -> None:
        """Camera thread: open, set up, then keep reading the newest frame until released."""
        try:
            cap = _open_capture(self.source, self.settings.backend, self.is_device)
        except Exception as exc:  # reported to open()
            with self._lock:
                self._open_error = f"Could not open camera source {self.source!r}: {exc}"
                self._ready.set()
            return
        with self._lock:
            if self._abandoned:
                cap.release()
                return
            if not cap.isOpened():
                cap.release()
                self._open_error = f"Could not open camera source {self.source!r}. {BUSY_HINT}"
                self._ready.set()
                return
            self._configure(cap)
            self._cap = cap
            self._running = True
            self._ready.set()
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    self._failures += 1
                    if self._failures > 200:  # about 2 seconds without frames: camera lost
                        log.error("Camera stopped sending frames")
                        self._running = False
                    time.sleep(0.01)
                    continue
                self._failures = 0
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
        finally:
            cap.release()  # in the same thread that opened it

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        elif self._cap is not None:
            self._cap.release()
        self._cap = None
        self._opened = False

    def __enter__(self) -> Camera:
        return self.open()

    def __exit__(self, *exc) -> None:
        self.release()

    # ------------------------------------------------------------------ reading
    def read(self, timeout: float = 2.0) -> np.ndarray | None:
        """Return the next frame (BGR), or None when the source has ended or failed."""
        if not self._opened:
            self.open()
        frame: np.ndarray | None = None
        if self._thread is not None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                with self._lock:
                    if self._frame is not None and self._frame_id != self._returned_id:
                        frame = self._frame
                        self._returned_id = self._frame_id
                        break
                if not self._running:
                    return None
                time.sleep(0.002)
            if frame is None:
                return None
        else:
            ok, frame = self._cap.read()
            if not ok:
                return None
        if self.settings.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return frame

    # ------------------------------------------------------------------ info
    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution if self._opened else (0, 0)

    @property
    def fps(self) -> float:
        return self._fps if self._opened else 0.0


@dataclass
class CameraProbe:
    """What one camera number gave when we tried it."""

    index: int
    ok: bool
    resolution: tuple[int, int] = (0, 0)
    frame: np.ndarray | None = field(default=None, repr=False)   # small preview, never saved
    message: str = ""


def probe_cameras(settings: CameraSettings, indices: Sequence[int] = range(5), open_timeout: float = 8.0,
                  preview_width: int = 320) -> list[CameraProbe]:
    """Try each camera number in turn and report which ones send pictures.

    Cameras are tried one after another, never at the same time: some drivers fail when two cameras are
    opened together. A missing number usually fails at once; a busy camera fails after `open_timeout`.
    """
    found: list[CameraProbe] = []
    for i in indices:
        cam = Camera(settings.model_copy(update={"threaded": True}), source=i, open_timeout=open_timeout)
        try:
            cam.open()
            frame = None
            for _ in range(8):  # the first pictures are often dark while the camera adjusts
                f = cam.read()
                if f is not None:
                    frame = f
            if frame is None:
                found.append(CameraProbe(i, False, cam.resolution, message="Opened but sent no picture"))
                continue
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (preview_width, max(1, int(h * preview_width / w))))
            found.append(CameraProbe(i, True, (w, h), small, "Working"))
        except CameraError as exc:
            busy = "did not respond" in str(exc)
            found.append(CameraProbe(i, False, message="Busy or not answering" if busy else "No camera"))
        finally:
            cam.release()
    return found
