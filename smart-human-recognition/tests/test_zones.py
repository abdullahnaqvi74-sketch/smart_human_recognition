from shr.config import ZoneConfig
from shr.zones.monitor import ZoneMonitor, point_in_polygon, segments_intersect


def test_segments_intersect():
    assert segments_intersect((0, 0), (1, 1), (0, 1), (1, 0))
    assert not segments_intersect((0, 0), (1, 0), (0, 1), (1, 1))
    assert segments_intersect((0, 0), (2, 0), (1, 0), (1, 1))  # touching end point


def test_point_in_polygon():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_polygon((0.5, 0.5), square)
    assert not point_in_polygon((1.5, 0.5), square)


def test_line_entry_exit_and_debounce():
    door = ZoneConfig(name="Door", type="line", points=[(0.5, 0.0), (0.5, 1.0)])
    zm = ZoneMonitor([door], min_line_interval_s=1.0)
    assert zm.update(1, (0.4, 0.5), 0.0) == []
    ev = zm.update(1, (0.6, 0.5), 0.1)
    assert len(ev) == 1
    first = ev[0].event_type
    assert zm.update(1, (0.4, 0.5), 0.2) == []          # jitter back within 1 s is ignored
    ev = zm.update(1, (0.6, 0.5), 2.0)                    # it was already on this side: no crossing seen
    ev = zm.update(1, (0.4, 0.5), 3.5)
    assert ev and ev[0].event_type != first               # crossing back is the opposite event


def test_polygon_needs_confirmation_and_reports_restricted():
    desk = ZoneConfig(name="Desk", type="polygon", restricted=True,
                      points=[(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)])
    zm = ZoneMonitor([desk], confirm_frames=3)
    assert zm.update(7, (0.7, 0.7)) == []
    assert zm.update(7, (0.7, 0.7)) == []
    ev = zm.update(7, (0.7, 0.7))
    assert [e.event_type for e in ev] == ["enter_restricted"]
    assert zm.restricted_zone_of(7) == "Desk"
    for _ in range(2):
        assert zm.update(7, (0.1, 0.1)) == []
    assert [e.event_type for e in zm.update(7, (0.1, 0.1))] == ["leave_restricted"]
    assert zm.restricted_zone_of(7) is None


def test_zone_config_validation():
    import pytest
    with pytest.raises(ValueError):
        ZoneConfig(name="bad", type="line", points=[(0.1, 0.1)])
    with pytest.raises(ValueError):
        ZoneConfig(name="bad", type="polygon", points=[(0.1, 0.1), (2.0, 0.2), (0.3, 0.3)])
