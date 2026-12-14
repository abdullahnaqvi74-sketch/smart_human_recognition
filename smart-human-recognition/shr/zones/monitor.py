"""Zone monitoring: entry/exit lines and restricted polygons.

All coordinates are FRACTIONS of the frame (0..1), so zones keep working
if the camera resolution changes. Each person is represented by their
"foot point": the bottom-centre of their box.

Line: when the foot point crosses the line, we log "entry" or "exit"
      depending on the side the person ends up on. If it is the wrong way
      round for your door, swap the two points in settings.yaml.
Polygon: we log "enter_zone"/"leave_zone" ("..._restricted" for restricted
      zones). The state must hold for a few frames first, so a jittery box
      on the edge does not create a flood of events.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from shr.config import ZoneConfig

Point = tuple[float, float]


def _cross(o: Point, a: Point, b: Point) -> float:
    """Cross product of OA x OB. Sign tells which side of line O->A point B is on."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p: Point, q: Point, r: Point) -> bool:
    return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and d1 != 0 and d2 != 0 and ((d3 > 0) != (d4 > 0)) and d3 != 0 and d4 != 0:
        return True
    if d1 == 0 and _on_segment(q1, p1, q2):
        return True
    if d2 == 0 and _on_segment(q1, p2, q2):
        return True
    if d3 == 0 and _on_segment(p1, q1, p2):
        return True
    return d4 == 0 and _on_segment(p1, q2, p2)


def point_in_polygon(pt: Point, poly: Sequence[Point]) -> bool:
    """Ray casting test."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


@dataclass
class ZoneCrossing:
    zone_name: str
    event_type: str     # entry | exit | enter_zone | leave_zone | enter_restricted | leave_restricted
    track_id: int
    restricted: bool


class ZoneMonitor:
    def __init__(self, zones: Sequence[ZoneConfig], confirm_frames: int = 3, min_line_interval_s: float = 1.0) -> None:
        self.zones = list(zones)
        self.confirm_frames = confirm_frames
        self.min_line_interval_s = min_line_interval_s
        self._prev: dict[int, Point] = {}
        self._inside: dict[tuple[int, str], bool] = {}
        self._pending: dict[tuple[int, str], tuple[bool, int]] = {}
        self._last_line_event: dict[tuple[int, str], float] = {}

    def update(self, track_id: int, point: Point, now: float = 0.0) -> list[ZoneCrossing]:
        events: list[ZoneCrossing] = []
        prev = self._prev.get(track_id)
        self._prev[track_id] = point
        for z in self.zones:
            key = (track_id, z.name)
            if z.type == "line":
                if prev is None or prev == point:
                    continue
                a, b = z.points
                if not segments_intersect(prev, point, a, b):
                    continue
                side = _cross(a, b, point)
                if side == 0 or now - self._last_line_event.get(key, -1e9) < self.min_line_interval_s:
                    continue
                self._last_line_event[key] = now
                events.append(ZoneCrossing(z.name, "entry" if side > 0 else "exit", track_id, z.restricted))
            else:
                inside_now = point_in_polygon(point, z.points)
                confirmed = self._inside.get(key, False)
                if inside_now == confirmed:
                    self._pending.pop(key, None)
                    continue
                state, count = self._pending.get(key, (inside_now, 0))
                count = count + 1 if state == inside_now else 1
                if count >= self.confirm_frames:
                    self._inside[key] = inside_now
                    self._pending.pop(key, None)
                    suffix = "restricted" if z.restricted else "zone"
                    events.append(ZoneCrossing(z.name, f"{'enter' if inside_now else 'leave'}_{suffix}",
                                               track_id, z.restricted))
                else:
                    self._pending[key] = (inside_now, count)
        return events

    def restricted_zone_of(self, track_id: int) -> str | None:
        for z in self.zones:
            if z.type == "polygon" and z.restricted and self._inside.get((track_id, z.name)):
                return z.name
        return None

    def forget(self, track_id: int) -> None:
        self._prev.pop(track_id, None)
        for store in (self._inside, self._pending, self._last_line_event):
            for key in [k for k in store if k[0] == track_id]:
                store.pop(key, None)
