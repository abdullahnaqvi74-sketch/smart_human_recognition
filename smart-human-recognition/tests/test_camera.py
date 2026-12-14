"""Camera opening: Windows backend choice and the open timeout (no real camera needed)."""

import time

import numpy as np
import pytest

from shr.camera import capture
from shr.camera.capture import Camera, CameraError
from shr.config import CameraSettings


class FakeCap:
    released = 0

    def __init__(self, opened=True, delay=0.0):
        time.sleep(delay)
        self.opened = opened

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return self.opened

    def read(self):
        return True, np.zeros((4, 4, 3), np.uint8)

    def set(self, *args):
        return True

    def get(self, prop):
        return 4.0

    def release(self):
        FakeCap.released += 1


def test_auto_on_windows_tries_directshow_first(monkeypatch):
    calls = []

    def fake_capture(source, backend=None):
        calls.append(backend)
        return FakeCap(opened=backend is None)   # DirectShow fails here, the default works

    monkeypatch.setattr(capture.sys, "platform", "win32")
    monkeypatch.setattr(capture.cv2, "VideoCapture", fake_capture)
    cap = capture._open_capture(0, "auto", True)
    assert cap.isOpened() and calls == [capture.cv2.CAP_DSHOW, None]


def test_slow_camera_gives_clear_error_and_is_released(monkeypatch):
    FakeCap.released = 0
    monkeypatch.setattr(capture, "_open_capture", lambda *a: FakeCap(delay=0.5))
    cam = Camera(CameraSettings(threaded=True), open_timeout=0.1)
    t = time.monotonic()
    with pytest.raises(CameraError, match="did not respond"):
        cam.open()
    assert time.monotonic() - t < 0.4                      # the caller is not kept waiting
    time.sleep(0.6)
    assert FakeCap.released == 1                           # the late camera is freed again


def test_camera_that_will_not_open(monkeypatch):
    monkeypatch.setattr(capture, "_open_capture", lambda *a: FakeCap(opened=False))
    with pytest.raises(CameraError, match="Could not open"):
        Camera(CameraSettings(threaded=False)).open()


def test_camera_opens_and_reads(monkeypatch):
    monkeypatch.setattr(capture, "_open_capture", lambda *a: FakeCap())
    with Camera(CameraSettings(threaded=False)) as cam:
        assert cam.read().shape == (4, 4, 3)


def test_threaded_camera_reads_and_releases_in_its_own_thread(monkeypatch):
    import threading

    threads = {}

    class ThreadCheckCap(FakeCap):
        def __init__(self):
            super().__init__()
            threads["open"] = threading.get_ident()

        def release(self):
            threads["release"] = threading.get_ident()

    monkeypatch.setattr(capture, "_open_capture", lambda *a: ThreadCheckCap())
    with Camera(CameraSettings(threaded=True)) as cam:
        assert cam.read().shape == (4, 4, 3) and cam.resolution == (4, 4)
    assert threads["open"] == threads["release"] != threading.get_ident()   # DirectShow needs this


def test_probe_cameras_reports_each_number(monkeypatch):
    def fake_open(source, backend, is_device):
        if source == 0:
            return FakeCap()
        if source == 2:
            return FakeCap(delay=0.5)                          # a busy camera that does not answer in time
        return FakeCap(opened=False)                           # no camera with this number

    monkeypatch.setattr(capture, "_open_capture", fake_open)
    probes = capture.probe_cameras(CameraSettings(threaded=False), indices=[0, 1, 2], open_timeout=0.1,
                                   preview_width=2)
    assert [(p.index, p.ok) for p in probes] == [(0, True), (1, False), (2, False)]
    assert probes[0].resolution == (4, 4) and probes[0].frame.shape == (2, 2, 3)   # small preview only
    assert probes[1].message == "No camera" and probes[2].message == "Busy or not answering"
