"""Exam seats (Phase 9, exam mode): which seat each person is in, and seats left empty.

A seat is a polygon in fractions of the frame. A person is "in" a seat when the centre of their box
is inside it. The box centre is used rather than the feet, because a desk usually hides the legs.

A seat only counts as IN USE after someone has sat there for `seat_claim_seconds`. That stops the
empty seats of a half-full room from being flagged. An in-use seat that stays empty for
`seat_empty_min_seconds` produces ONE notice; it can produce another only after someone sits there
again. A notice says the seat was empty, nothing more: people leave for the toilet or to ask for
paper, and the invigilator knows why.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from shr.config import SeatConfig
from shr.zones.monitor import point_in_polygon

Point = tuple[float, float]


@dataclass
class SeatState:
    name: str
    points: list[Point]
    occupant: int | None = None            # track ID right now (a temporary label, never an identity)
    last_occupant: int | None = None
    last_student_id: int | None = None     # last CONFIRMED student seen in this seat
    occupied_since: float | None = None
    last_seen: float | None = None
    in_use: bool = False
    notified: bool = False

    @property
    def occupied(self) -> bool:
        return self.occupant is not None


@dataclass
class SeatEmpty:
    seat: str
    track_id: int | None
    student_id: int | None
    empty_seconds: float


def seat_reason(seat: str, seconds: float) -> str:
    """'Seat A1 empty for 3 min' (seconds under two minutes)."""
    span = f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"
    return f"Seat {seat} empty for {span}"


def grid_seats(rows: int, cols: int, area: tuple[float, float, float, float] = (0.05, 0.25, 0.95, 0.95),
               gap: float = 0.1) -> list[SeatConfig]:
    """Rectangular seats in a rows x cols grid inside `area` (x1, y1, x2, y2). Rows are A, B, C... from the top.

    `gap` is the share of each cell left empty between seats.
    """
    if rows < 1 or cols < 1 or rows > 26:
        raise ValueError("Use 1-26 rows and at least 1 column.")
    x1, y1, x2, y2 = area
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("The area must be x1 y1 x2 y2 fractions with x1 < x2 and y1 < y2.")
    cw, ch = (x2 - x1) / cols, (y2 - y1) / rows
    mx, my = cw * gap / 2, ch * gap / 2
    seats = []
    for r in range(rows):
        for c in range(cols):
            ax, ay = x1 + c * cw + mx, y1 + r * ch + my
            bx, by = x1 + (c + 1) * cw - mx, y1 + (r + 1) * ch - my
            pts = [(round(ax, 3), round(ay, 3)), (round(bx, 3), round(ay, 3)),
                   (round(bx, 3), round(by, 3)), (round(ax, 3), round(by, 3))]
            seats.append(SeatConfig(name=f"{chr(65 + r)}{c + 1}", points=pts))
    return seats


class SeatMonitor:
    def __init__(self, seats: Sequence[SeatConfig], claim_seconds: float, empty_seconds: float,
                 gap_tolerance: float = 1.0) -> None:
        self.claim_seconds = claim_seconds
        self.empty_seconds = empty_seconds
        self.gap_tolerance = gap_tolerance
        self.seats = [SeatState(s.name, [tuple(p) for p in s.points]) for s in seats]

    def seat_of(self, point: Point) -> str | None:
        for s in self.seats:
            if point_in_polygon(point, s.points):
                return s.name
        return None

    def update(self, people: Sequence[tuple[int, Point, int | None]], now: float) -> tuple[dict[int, str], list[SeatEmpty]]:
        """`people` = (track_id, box centre as fractions, confirmed student_id or None).

        Returns {track_id: seat name} for everyone in a seat, and any new empty-seat notices.
        """
        where: dict[int, str] = {}
        inside: dict[str, tuple[int, int | None]] = {}
        for tid, pt, student_id in people:
            name = self.seat_of(pt)
            if name is not None:
                where[tid] = name
                inside.setdefault(name, (tid, student_id))   # two people in one seat: keep the first

        notices: list[SeatEmpty] = []
        for s in self.seats:
            hit = inside.get(s.name)
            if hit is not None:
                tid, student_id = hit
                if s.occupant is None and (s.last_seen is None or now - s.last_seen > self.gap_tolerance):
                    s.occupied_since = now                   # a new sitting, not a one-frame dropout
                s.occupant, s.last_occupant, s.last_seen = tid, tid, now
                if student_id is not None:
                    s.last_student_id = student_id
                if s.occupied_since is not None and now - s.occupied_since >= self.claim_seconds:
                    s.in_use = True
                s.notified = False
                continue
            if s.last_seen is not None and now - s.last_seen <= self.gap_tolerance:
                continue                                     # a missed frame does not empty a seat
            s.occupant = None
            if s.in_use and not s.notified and s.last_seen is not None and now - s.last_seen >= self.empty_seconds:
                s.notified = True
                notices.append(SeatEmpty(s.name, s.last_occupant, s.last_student_id, now - s.last_seen))
        return where, notices

    def states(self) -> list[SeatState]:
        return self.seats
