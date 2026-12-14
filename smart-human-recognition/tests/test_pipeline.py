"""End-to-end test of the pipeline with fake models (no camera or model files needed)."""

from datetime import datetime, timedelta

import numpy as np

from shr.activity.synthetic import CLASS_PARAMS, synthetic_pose
from shr.config import ZoneConfig
from shr.face.detector import FaceDetection
from shr.pipeline.events import ActivitySegment, AlertRaised, AttendanceObserved, ZoneCrossed
from shr.pipeline.factory import LiveSession
from shr.pipeline.overlay import draw_result
from shr.pipeline.pipeline import Pipeline, PipelineOptions
from shr.tracking.detector import Detection

W, H = 640, 480


class FakeTracker:
    """One person walking from left to right, holding a phone."""

    def __init__(self):
        self.i = 0

    def box(self):
        x = 100 + self.i * 6
        return np.array([x, 60, x + 120, 420], np.float32)

    def update(self, frame):
        b = self.box()
        self.i += 1
        person = Detection(b, 0.9, 0, "person", track_id=1)
        phone = Detection(np.array([b[0] + 70, 220, b[0] + 100, 260], np.float32), 0.7, 67, "cell phone")
        return [person], [phone]


class FakeFaceDetector:
    def __init__(self, tracker):
        self.tracker = tracker

    def detect(self, frame):
        b = self.tracker.box()
        return [FaceDetection(np.array([b[0] + 30, 70, b[0] + 90, 130], np.float32), np.zeros((5, 2), np.float32),
                              0.95, np.zeros(15, np.float32))]


class FakeEmbedder:
    model_name = "fake"

    def __init__(self, emb):
        self.emb = emb

    def embed(self, frame, face):
        return self.emb


class FakePose:
    def estimate(self, frame, bbox=None):
        return synthetic_pose(0.0, CLASS_PARAMS["standing"], 100.0, 1, np.array([bbox[0] + 60, 260.0]))

    def close(self):
        pass


class FakeActivity:
    window_size, stride, sample_rate_hz = 5, 2, 10.0

    def __init__(self):
        self.calls = 0

    def predict(self, lms, times):
        self.calls += 1
        return ("walking", 0.9) if self.calls > 3 else ("standing", 0.9)


def make_pipeline(settings, sink, session_id=1):
    settings.zones = [ZoneConfig(name="Middle line", type="line", points=[(0.5, 0.0), (0.5, 1.0)])]
    settings.alerts.object_min_seconds = 2.0
    tracker = FakeTracker()
    emb = np.ones(128, np.float32) / np.sqrt(128)
    return Pipeline(settings, PipelineOptions(), session_id=session_id, sink=sink,
                    gallery_templates=[(42, "Ada", emb)], tracker=tracker, face_detector=FakeFaceDetector(tracker),
                    embedder=FakeEmbedder(emb), pose_estimator=FakePose(), activity_classifier=FakeActivity())


def test_pipeline_produces_expected_events(settings):
    events = []
    p = make_pipeline(settings, events.append)
    frame = np.zeros((H, W, 3), np.uint8)
    result = None
    for i in range(60):
        result = p.process(frame, now=1000.0 + i * 0.1)
    p.close()

    attendance = [e for e in events if isinstance(e, AttendanceObserved)]
    assert len(attendance) == 1 and attendance[0].student_id == 42      # once, after 3 confirmations
    assert any(isinstance(e, ZoneCrossed) for e in events)
    alerts = [e for e in events if isinstance(e, AlertRaised)]
    assert alerts and alerts[0].alert_type == "object_visible" and alerts[0].priority == "low"
    segments = [e for e in events if isinstance(e, ActivitySegment)]
    assert {s.activity for s in segments} >= {"standing", "walking"}

    t = result.tracks[0]
    assert t.identity.status == "matched" and t.student_name == "Ada"
    assert t.watched_object is not None and t.landmarks is not None
    img = draw_result(frame, result, settings)
    assert img.shape == frame.shape and img.any()


def test_missing_models_switch_modules_off(settings):
    settings.models.face_detector = "models/does_not_exist.onnx"
    settings.models.pose_landmarker = "models/does_not_exist.task"
    settings.models.activity_classifier = "models/does_not_exist.joblib"
    p = Pipeline(settings, PipelineOptions(), tracker=FakeTracker())
    assert not p.options.face and not p.options.pose and not p.options.activity
    assert len(p.warnings) >= 3
    r = p.process(np.zeros((H, W, 3), np.uint8))
    assert len(r.tracks) == 1


def test_live_session_writes_to_database(settings, services, admin_id):
    ada = services.students.create("S1", "Ada", consent_given=True, consent_version="1.0", actor_id=admin_id)
    emb = np.ones(128, np.float32) / np.sqrt(128)
    services.students.add_templates(ada, [emb] * 3, "fake", actor_id=admin_id)
    sid = services.attendance.create_session("Lab", datetime.now() - timedelta(minutes=1))
    services.attendance.open_session(sid, admin_id)
    settings.alerts.object_min_seconds = 0.0

    tracker = FakeTracker()
    live = LiveSession(settings, services, PipelineOptions(), session_id=sid, tracker=tracker,
                       face_detector=FakeFaceDetector(tracker), embedder=FakeEmbedder(emb), pose_estimator=FakePose(),
                       activity_classifier=FakeActivity())
    frame = np.zeros((H, W, 3), np.uint8)
    for _ in range(30):
        live.process(frame)
    live.close()

    assert live.writer.errors == 0
    records = services.attendance.records(sid)
    assert records.iloc[0]["status"] == "present" and records.iloc[0]["method"] == "face"
    pending = services.alerts.list("pending")
    assert pending and pending[0]["snapshot_path"]


class TwoPeopleTracker:
    """Two people sitting side by side, very close together."""

    def update(self, frame):
        a = Detection(np.array([100, 60, 220, 420], np.float32), 0.9, 0, "person", track_id=1)
        b = Detection(np.array([150, 60, 270, 420], np.float32), 0.9, 0, "person", track_id=2)
        return [a, b], []


def test_two_people_close_together_raise_review_items(settings):
    settings.alerts.close_person_min_seconds = 1.0
    events = []
    p = Pipeline(settings, PipelineOptions(face=False, activity=False, zones=False), sink=events.append,
                 tracker=TwoPeopleTracker(), pose_estimator=FakePose())
    frame = np.zeros((H, W, 3), np.uint8)
    result = None
    for i in range(20):
        result = p.process(frame, now=2000.0 + i * 0.1)
    assert all(t.close_person for t in result.tracks)
    alerts = [e for e in events if isinstance(e, AlertRaised)]
    assert {a.track_id for a in alerts} == {1, 2}
    assert all(a.alert_type == "close_person" for a in alerts)
