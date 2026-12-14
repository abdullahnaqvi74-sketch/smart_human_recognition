import numpy as np

from shr.activity.synthetic import CLASS_PARAMS, synthetic_pose
from shr.alerts.body_pose import hand_raised, hands_hidden, lean_side
from shr.alerts.durations import DurationTracker
from shr.alerts.engine import AlertEngine
from shr.alerts.head_pose import HeadOrientation, estimate_head_orientation
from shr.config import AlertSettings
from shr.face.gallery import MatchDecision
from shr.pipeline.state import TrackState
from shr.pose import landmarks as L
from shr.tracking.detector import Detection


def _track(tid=1):
    return TrackState(track_id=tid, bbox=np.array([0, 0, 100, 200], np.float32), conf=0.9, first_seen=0, last_seen=0)


def _phone():
    return Detection(np.array([10, 10, 20, 20], np.float32), 0.7, 67, "cell phone")


def run(engine, track, start, end, step=0.1):
    """Call the engine every `step` seconds, like the live pipeline does every frame."""
    decisions = []
    t = start
    while t <= end + 1e-9:
        d = engine.evaluate(track, round(t, 3))
        if d is not None:
            decisions.append((round(t, 3), d))
        t += step
    return decisions


def test_duration_tracker_tolerates_short_gaps():
    d = DurationTracker(gap_tolerance=1.0)
    assert d.update("k", True, 0.0) == 0.0
    assert d.update("k", False, 0.5) == 0.0
    assert d.update("k", True, 0.9) == 0.9      # inactive for less than 1 s: timer continues
    d.update("k", False, 2.5)                   # inactive for more than 1 s: timer resets
    assert d.update("k", True, 3.0) == 0.0


def test_single_indicator_is_low_and_respects_cooldown():
    engine = AlertEngine(AlertSettings(object_min_seconds=2, cooldown_seconds=60))
    t = _track()
    t.watched_object = _phone()
    decisions = run(engine, t, 0.0, 10.0)
    assert len(decisions) == 1                   # later ones are held back by the cooldown
    when, decision = decisions[0]
    assert 2.0 <= when <= 2.2
    assert decision.priority == "low" and decision.kinds == ["object_visible"]


def test_combined_indicators_escalate_through_cooldown():
    engine = AlertEngine(AlertSettings(object_min_seconds=1, head_down_min_seconds=1, cooldown_seconds=60))
    t = _track()
    t.watched_object = _phone()
    first = run(engine, t, 0.0, 1.5)
    assert [d.priority for _, d in first] == ["low"]
    t.head = HeadOrientation("down", 0.0, 0.5)
    later = run(engine, t, 1.6, 4.0)
    assert [d.priority for _, d in later] == ["medium"]   # escalation passes the cooldown once
    decision = later[0][1]
    assert "object_visible" in decision.alert_type and "head_down" in decision.alert_type


def test_restricted_zone_counts_double():
    engine = AlertEngine(AlertSettings())
    t = _track()
    t.restricted_zone = "Staff desk"
    assert engine.evaluate(t, 0.0).priority == "medium"


def test_unrecognised_person_only_after_face_checked():
    engine = AlertEngine(AlertSettings(unknown_person_min_seconds=1))
    t = _track()
    assert run(engine, t, 0.0, 5.0) == []       # face never seen: no alert
    t.identity.history.append((5.0, "unknown", None, 0.1))
    decisions = run(engine, t, 5.1, 7.0)
    assert [d.kinds for _, d in decisions] == [["unrecognised_person"]]


def test_disabled_engine_never_alerts():
    engine = AlertEngine(AlertSettings(enabled=False))
    t = _track()
    t.restricted_zone = "X"
    assert engine.evaluate(t, 0.0) is None


def test_head_orientation_from_landmarks():
    lm = synthetic_pose(0.0, CLASS_PARAMS["standing"], 100.0, 1, np.array([300.0, 300.0]))
    assert estimate_head_orientation(lm).label == "forward"
    turned = lm.copy()
    turned[L.NOSE, 0] = turned[L.LEFT_EAR, 0]
    assert estimate_head_orientation(turned).label == "turned"
    down = lm.copy()
    down[L.NOSE, 1] += 40
    assert estimate_head_orientation(down).label == "down"
    hidden = lm.copy()
    hidden[L.NOSE, 3] = 0.1
    assert estimate_head_orientation(hidden).label == "unknown"


def test_match_decision_dataclass():
    assert MatchDecision("unknown", None, 0.0).second_score == -1.0


# ---------------------------------------------------------------- exam-mode posture indicators
def _standing():
    return synthetic_pose(0.0, CLASS_PARAMS["standing"], 100.0, 1, np.array([300.0, 300.0]))


def test_hand_raised_from_landmarks():
    lm = _standing()
    assert not hand_raised(lm)
    up = lm.copy()
    up[L.RIGHT_WRIST, 1] = up[L.RIGHT_SHOULDER, 1] - 80     # wrist well above the shoulder
    assert hand_raised(up)
    hidden = up.copy()
    hidden[L.RIGHT_WRIST, 3] = 0.1                           # not visible: cannot say it is raised
    assert not hand_raised(hidden)
    assert not hand_raised(None)


def test_lean_side_from_landmarks():
    lm = _standing()
    assert abs(lean_side(lm)) < 0.25
    leaning = lm.copy()
    for j in (L.LEFT_SHOULDER, L.RIGHT_SHOULDER):
        leaning[j, 0] += 50                                  # shoulders shifted right of the hips
    assert lean_side(leaning) > 0.25
    no_hips = lm.copy()
    no_hips[L.LEFT_HIP, 3] = 0.1                             # hips behind a desk: no answer
    assert lean_side(no_hips) is None


def test_hands_hidden_from_landmarks():
    lm = _standing()
    assert not hands_hidden(lm)
    hidden = lm.copy()
    hidden[[L.LEFT_WRIST, L.RIGHT_WRIST], 3] = 0.1
    assert hands_hidden(hidden)
    away = hidden.copy()
    away[L.LEFT_SHOULDER, 3] = 0.1                           # shoulders not both visible: say nothing
    assert not hands_hidden(away)


def test_posture_indicators_need_their_minimum_duration():
    s = AlertSettings(lean_min_seconds=3, hands_hidden_min_seconds=3, close_person_min_seconds=3,
                      cooldown_seconds=60)
    for attr, value, kind in (("lean", -0.4, "leaning"), ("hands_hidden", True, "hands_hidden"),
                              ("close_person", True, "close_person")):
        engine = AlertEngine(s)
        t = _track()
        setattr(t, attr, value)
        decisions = run(engine, t, 0.0, 5.0)
        assert len(decisions) == 1, kind
        when, decision = decisions[0]
        assert 3.0 <= when <= 3.2 and decision.kinds == [kind] and decision.priority == "low"


def test_small_lean_is_ignored():
    engine = AlertEngine(AlertSettings(lean_min_seconds=1, lean_threshold=0.25))
    t = _track()
    t.lean = 0.1
    assert run(engine, t, 0.0, 5.0) == []


def test_raised_hand_never_raises_priority():
    engine = AlertEngine(AlertSettings(hand_raised_min_seconds=1, object_min_seconds=1, cooldown_seconds=60))
    t = _track()
    t.hand_raised = True
    t.watched_object = _phone()
    decisions = run(engine, t, 0.0, 3.0)
    assert len(decisions) == 1
    decision = decisions[0][1]
    assert set(decision.kinds) == {"hand_raised", "object_visible"}
    assert decision.priority == "low"                        # hand counts zero, phone counts one


def test_reasons_describe_observations_only():
    s = AlertSettings(head_away_min_seconds=1, lean_min_seconds=1, hand_raised_min_seconds=1)
    engine = AlertEngine(s)
    t = _track()
    t.head = HeadOrientation("turned", -0.6, 0.0)
    t.lean = 0.5
    t.hand_raised = True
    reasons = " ".join(run(engine, t, 0.0, 2.0)[0][1].reasons).lower()
    assert "left of the image" in reasons and "right of the image" in reasons
    for word in ("cheat", "suspicious", "violation", "misconduct"):
        assert word not in reasons
