"""Measure how long a condition has been true without resetting on one missed frame."""

from __future__ import annotations

from collections.abc import Hashable


class DurationTracker:
    def __init__(self, gap_tolerance: float = 1.0) -> None:
        self.gap_tolerance = gap_tolerance
        self._start: dict[Hashable, float] = {}
        self._last: dict[Hashable, float] = {}

    def update(self, key: Hashable, active: bool, now: float) -> float:
        """Record the state at time `now`; return how long it has been continuously active (seconds)."""
        if active:
            if key not in self._start or now - self._last.get(key, now) > self.gap_tolerance:
                self._start[key] = now
            self._last[key] = now
            return now - self._start[key]
        if key in self._last and now - self._last[key] > self.gap_tolerance:
            self._start.pop(key, None)
            self._last.pop(key, None)
        return 0.0

    def forget(self, prefix) -> None:
        """Drop every key whose first element is `prefix` (e.g. a track ID)."""
        for key in [k for k in self._start if isinstance(k, tuple) and k and k[0] == prefix]:
            self._start.pop(key, None)
            self._last.pop(key, None)
