import numpy as np

from shr.activity.synthetic import CLASS_PARAMS, synthetic_pose
from shr.pose.features import (
    FRAME_FEATURE_NAMES,
    SEQUENCE_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    frame_features,
    joint_angle,
    resample_indices,
    sequence_features,
    window_features,
)


def _window(label="walking", n=20, rate=10.0):
    times = np.arange(n) / rate
    lms = [synthetic_pose(float(t), CLASS_PARAMS[label], 100.0, 1, np.array([300.0, 300.0])) for t in times]
    return lms, times


def test_joint_angle():
    assert abs(joint_angle((1, 0), (0, 0), (0, 1)) - 90.0) < 1e-6
    assert abs(joint_angle((-1, 0), (0, 0), (1, 0)) - 180.0) < 1e-6


def test_feature_lengths_match_names():
    lms, times = _window()
    assert len(frame_features(lms[0])) == len(FRAME_FEATURE_NAMES)
    assert len(window_features(lms, times)) == len(WINDOW_FEATURE_NAMES)
    assert sequence_features(lms, times).shape == (20, len(SEQUENCE_FEATURE_NAMES))


def test_features_are_scale_invariant():
    lms, times = _window("standing")
    big = [x.copy() for x in lms]
    for x in big:
        x[:, :2] *= 2.0
    assert np.allclose(window_features(lms, times), window_features(big, times), atol=1e-3)


def test_walking_moves_faster_than_standing():
    speed = WINDOW_FEATURE_NAMES.index("speed_mean")
    assert window_features(*_window("walking"))[speed] > 5 * window_features(*_window("standing"))[speed]


def test_too_many_missing_frames_gives_none():
    lms, times = _window()
    lms = [None if i % 2 else x for i, x in enumerate(lms)]
    assert window_features(lms, times, max_missing_ratio=0.3) is None


def test_resample_indices():
    times = np.arange(0, 3, 1 / 30)  # 30 fps for 3 s
    idx = resample_indices(times, 10)
    assert 29 <= len(idx) <= 31
    assert np.allclose(np.diff(times[idx]).mean(), 0.1, atol=0.01)
