"""Exam seats: grid helper, settings checks, seat monitor and the empty-seat review item."""

import numpy as np
import pytest
from pydantic import ValidationError

from shr.config import ExamSettings, SeatConfig
from shr.pipeline.events import AlertRaised
from shr.pipeline.pipeline import Pipeline, PipelineOptions
from shr.tracking.detector import Detection
from shr.zones.seats import SeatMonitor, grid_seats, seat_reason

SEAT = SeatConfig(name="A1", points=[(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)])
IN, OUT = (0.25, 0.25), (0.75, 0.75)


def run(monitor, schedule, step=1.0):
    """schedule = [(start, end, point or None)], one update per `step` seconds. Returns all notices."""
    notices = []
    for start, end, pt in schedule:
        t = start
        while t < end:
            _, n = monitor.update([(7, pt, 42)] if pt else [], t)
            notices += n
            t += step
    return notices


def test_grid_seats_names_and_bounds():
    seats = grid_seats(2, 3)
    assert [s.name for s in seats] == ["A1", "A2", "A3", "B1", "B2", "B3"]
    for s in seats:
        assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in s.points)
    with pytest.raises(ValueError):
        grid_seats(0, 3)
    with pytest.raises(ValueError):
        grid_seats(2, 2, area=(0.8, 0.2, 0.2, 0.9))


def test_seat_settings_are_checked():
    with pytest.raises(ValidationError):
        SeatConfig(name="X", points=[(0, 0), (1, 1)])
    with pytest.raises(ValidationError):
        SeatConfig(name="X", points=[(0, 0), (1.5, 0), (1, 1)])
    with pytest.raises(ValidationError):
        ExamSettings(seats=[SEAT, SEAT])


def test_seat_reason_wording():
    assert seat_reason("B2", 45) == "Seat B2 empty for 45 s"
    assert seat_reason("B2", 200) == "Seat B2 empty for 3 min"


def test_seat_never_used_is_never_flagged():
    m = SeatMonitor([SEAT], claim_seconds=30, empty_seconds=60)
    assert run(m, [(0, 20, IN), (20, 200, None)]) == []      # sat for only 20 s: not "in use"


def test_empty_in_use_seat_flagged_once_and_again_after_return():
    m = SeatMonitor([SEAT], claim_seconds=30, empty_seconds=60)
    first = run(m, [(0, 40, IN), (40, 200, OUT)])
    assert len(first) == 1
    n = first[0]
    assert n.seat == "A1" and n.track_id == 7 and n.student_id == 42 and 60 <= n.empty_seconds < 62
    again = run(m, [(200, 205, IN), (205, 300, None)])
    assert len(again) == 1                                    # back in the seat, then left again


def test_short_dropout_does_not_empty_a_seat():
    m = SeatMonitor([SEAT], claim_seconds=2, empty_seconds=5, gap_tolerance=1.0)
    notices = []
    for i in range(100):
        t = i * 0.1
        visible = i % 7 != 3                                  # the detector misses one frame in seven
        _, n = m.update([(7, IN, None)] if visible else [], t)
        notices += n
        assert m.states()[0].occupied                         # never flickers to empty
    assert notices == []


class LeavingTracker:
    """One person sits in seat A1, then leaves the room."""

    def __init__(self):
        self.i = 0

    def update(self, frame):
        self.i += 1
        if self.i > 30:
            return [], []
        return [Detection(np.array([100, 100, 200, 200], np.float32), 0.9, 0, "person", track_id=3)], []


def test_pipeline_marks_seat_and_raises_empty_seat_item(settings):
    settings.exam = ExamSettings(seat_claim_seconds=1, seat_empty_min_seconds=2, seats=[SEAT])
    events = []
    p = Pipeline(settings, PipelineOptions(face=False, pose=False, activity=False), sink=events.append,
                 tracker=LeavingTracker())
    frame = np.zeros((480, 640, 3), np.uint8)
    seats_seen = []
    for i in range(80):
        r = p.process(frame, now=3000.0 + i * 0.1)
        seats_seen += [t.seat for t in r.tracks]
        assert r.seats and r.seats[0].name == "A1"
    assert seats_seen and set(seats_seen) == {"A1"}
    empty = [e for e in events if isinstance(e, AlertRaised) and e.alert_type == "seat_empty"]
    assert len(empty) == 1 and empty[0].seat == "A1" and empty[0].track_id == 3
    assert empty[0].reasons == ["Seat A1 empty for 2 s"]


def test_seats_off_without_zones_option(settings):
    settings.exam = ExamSettings(seats=[SEAT])
    p = Pipeline(settings, PipelineOptions(face=False, pose=False, activity=False, zones=False),
                 tracker=LeavingTracker())
    assert p.seats is None


def test_old_database_gets_seat_column(services):
    from sqlalchemy import inspect, text

    db = services.db
    with db.engine.begin() as conn:
        conn.execute(text("ALTER TABLE review_alerts DROP COLUMN seat"))      # pretend it is an old database
    assert "seat" not in {c["name"] for c in inspect(db.engine).get_columns("review_alerts")}
    db.create_all()
    assert "seat" in {c["name"] for c in inspect(db.engine).get_columns("review_alerts")}
    aid = services.alerts.create(alert_type="seat_empty", priority="low", reasons=["Seat A1 empty for 3 min"],
                                 seat="A1")
    assert services.alerts.list()[0]["id"] == aid and services.alerts.list()[0]["seat"] == "A1"


def test_seat_file_round_trip_and_loading(tmp_path, monkeypatch):
    from shr.config import load_settings, read_seats_file, write_seats_file

    path = tmp_path / "seats.yaml"
    assert read_seats_file(path) == []                       # no file yet: no seats
    write_seats_file(grid_seats(2, 2), path)
    assert [s.name for s in read_seats_file(path)] == ["A1", "A2", "B1", "B2"]
    with pytest.raises(ValidationError):
        write_seats_file([SEAT, SEAT], path)                  # duplicate names are refused
    assert len(read_seats_file(path)) == 4                    # and the old file is kept

    cfg = tmp_path / "settings.yaml"
    cfg.write_text(f"exam:\n  seats_file: {path.as_posix()}\n", encoding="utf-8")
    assert [s.name for s in load_settings(cfg).exam.seats] == ["A1", "A2", "B1", "B2"]
    cfg.write_text(f"exam:\n  seats_file: {path.as_posix()}\n  seats:\n    - name: Z9\n"
                   "      points: [[0, 0], [0.1, 0], [0.1, 0.1]]\n", encoding="utf-8")
    assert [s.name for s in load_settings(cfg).exam.seats] == ["Z9"]   # settings.yaml seats win
