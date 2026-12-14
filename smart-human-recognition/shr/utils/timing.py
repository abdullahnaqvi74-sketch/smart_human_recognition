"""Frame-rate and per-stage timing helpers (used to find slow parts in Phase 11)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


class FpsMeter:
    """Smoothed frames-per-second counter."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.fps = 0.0
        self._last: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._last = now
        return self.fps


class StageTimer:
    """Collects how many milliseconds each named stage took in one frame.

    Usage:
        timer = StageTimer()
        with timer("detect"):
            ...
        print(timer.timings)   # {"detect": 12.3}
    """

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0
