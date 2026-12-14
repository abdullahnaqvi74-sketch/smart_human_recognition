"""Load and validate project settings from config/settings.yaml and .env.

Every other module receives a `Settings` object, so the behaviour of the whole
system can be changed from one YAML file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def resolve_path(path: str | Path | None) -> Path | None:
    """Turn a path from the config file into an absolute path inside the project."""
    if path is None or str(path).strip() == "":
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def relative_to_root(path: str | Path) -> str:
    """Return a path relative to the project folder when possible (used when storing paths)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


class _Section(BaseModel):
    # "forbid" turns a typo in settings.yaml into a clear error instead of a silent default.
    model_config = ConfigDict(extra="forbid")


class CameraSettings(_Section):
    source: int | str = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    flip_horizontal: bool = False
    threaded: bool = True
    backend: Literal["auto", "dshow", "msmf", "v4l2", "avfoundation"] = "auto"


class ProcessingSettings(_Section):
    inference_size: int = 640
    face_every_n_frames: int = Field(3, ge=1)
    max_pose_people: int = Field(6, ge=0)
    track_timeout_s: float = 2.0
    show_names: bool = True
    debug_overlay: bool = False


class ModelSettings(_Section):
    device: str | None = None
    person_detector: str = "models/yolo11n.pt"
    object_detector: str | None = None
    tracker: str = "bytetrack.yaml"
    face_detector: str = "models/face_detection_yunet_2023mar.onnx"
    face_recognizer: str = "models/face_recognition_sface_2021dec.onnx"
    pose_landmarker: str = "models/pose_landmarker_lite.task"
    activity_classifier: str = "models/activity_classifier.joblib"


class DetectionSettings(_Section):
    person_conf: float = 0.40
    object_conf: float = 0.45
    object_classes: list[str] = Field(default_factory=lambda: ["cell phone"])
    object_every_n_frames: int = Field(2, ge=1)


class FaceSettings(_Section):
    detect_score_threshold: float = 0.80
    min_face_size: int = 48
    match_threshold: float = 0.45
    review_threshold: float = 0.36
    min_margin: float = 0.05
    confirmations_required: int = Field(3, ge=1)
    confirmation_window_s: float = 10.0
    reverify_every_s: float = 30.0
    enrollment_min_images: int = Field(3, ge=1)
    enrollment_min_face_size: int = 100
    enrollment_min_sharpness: float = 60.0

    @model_validator(mode="after")
    def _check_thresholds(self) -> FaceSettings:
        if self.review_threshold > self.match_threshold:
            raise ValueError("face.review_threshold must be lower than or equal to face.match_threshold")
        return self


class ActivitySettings(_Section):
    sample_rate_hz: float = Field(10.0, gt=0)
    window_size: int = Field(20, ge=4)
    stride: int = Field(5, ge=1)
    min_visibility: float = 0.5
    max_missing_ratio: float = 0.3
    min_confidence: float = 0.5
    smoothing: int = Field(3, ge=1)
    classes: list[str] = Field(
        default_factory=lambda: ["sitting", "standing", "walking", "running", "upstairs", "downstairs"]
    )


class AlertSettings(_Section):
    enabled: bool = True
    object_min_seconds: float = 5.0
    head_away_min_seconds: float = 8.0
    head_down_min_seconds: float = 15.0
    unknown_person_min_seconds: float = 10.0
    gap_tolerance_seconds: float = 1.0
    cooldown_seconds: float = 120.0
    yaw_threshold: float = 0.35
    pitch_down_threshold: float = 0.22
    # Exam-mode posture indicators (pose-based). Each needs its minimum duration before it counts.
    hand_raised_min_seconds: float = 2.0
    lean_min_seconds: float = 8.0
    lean_threshold: float = 0.25
    hands_hidden_min_seconds: float = 20.0
    close_person_min_seconds: float = 15.0
    close_person_ratio: float = Field(0.6, gt=0)
    save_snapshots: bool = True


class ZoneConfig(_Section):
    name: str
    type: Literal["line", "polygon"]
    points: list[tuple[float, float]]
    restricted: bool = False

    @model_validator(mode="after")
    def _check_points(self) -> ZoneConfig:
        if self.type == "line" and len(self.points) != 2:
            raise ValueError(f"Zone '{self.name}': a line needs exactly 2 points")
        if self.type == "polygon" and len(self.points) < 3:
            raise ValueError(f"Zone '{self.name}': a polygon needs at least 3 points")
        for x, y in self.points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"Zone '{self.name}': points are fractions of the frame and must be between 0 and 1"
                )
        return self


class SeatConfig(_Section):
    """One exam seat: a polygon in fractions of the frame, drawn around where that person sits."""

    name: str
    points: list[tuple[float, float]]

    @model_validator(mode="after")
    def _check_points(self) -> SeatConfig:
        if len(self.points) < 3:
            raise ValueError(f"Seat '{self.name}': a seat needs at least 3 points")
        for x, y in self.points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Seat '{self.name}': points are fractions of the frame and must be between 0 and 1")
        return self


class ExamSettings(_Section):
    seat_claim_seconds: float = Field(30.0, ge=0)
    seat_empty_min_seconds: float = Field(180.0, gt=0)
    # Seats listed here win. When this list is empty, seats are read from `seats_file`,
    # which is the file the dashboard's seat editor saves to.
    seats: list[SeatConfig] = Field(default_factory=list)
    seats_file: str | None = "config/seats.yaml"

    @model_validator(mode="after")
    def _unique_names(self) -> ExamSettings:
        names = [s.name for s in self.seats]
        if len(names) != len(set(names)):
            raise ValueError("exam.seats: every seat needs a different name")
        return self


class AttendanceSettings(_Section):
    late_after_minutes: int = 10


class DatabaseSettings(_Section):
    url: str = "sqlite:///data/shr.db"


class PrivacySettings(_Section):
    consent_version: str = "1.0"
    retention_days: int = 90
    snapshot_dir: str = "data/snapshots"


class Settings(_Section):
    camera: CameraSettings = Field(default_factory=CameraSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    face: FaceSettings = Field(default_factory=FaceSettings)
    activity: ActivitySettings = Field(default_factory=ActivitySettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    zones: list[ZoneConfig] = Field(default_factory=list)
    exam: ExamSettings = Field(default_factory=ExamSettings)
    attendance: AttendanceSettings = Field(default_factory=AttendanceSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    log_level: str = "INFO"

    @property
    def database_url(self) -> str:
        """Database URL with relative SQLite paths turned into absolute ones.

        The environment variable SHR_DATABASE_URL overrides the YAML value.
        """
        url = os.getenv("SHR_DATABASE_URL") or self.database.url
        prefix = "sqlite:///"
        if url.startswith(prefix) and not url.startswith("sqlite:////"):
            rest = url[len(prefix):]
            if rest and rest != ":memory:" and not Path(rest).is_absolute():
                url = prefix + (PROJECT_ROOT / rest).as_posix()
        return url

    @property
    def demo_mode(self) -> bool:
        """True on the public cloud demo (environment variable SHR_DEMO_MODE=1).

        The demo holds fictional people only, so it turns off everything that would take in real
        biometric data: the camera pages and adding face photos at enrolment.
        """
        return os.getenv("SHR_DEMO_MODE", "").strip().lower() in {"1", "true", "yes", "on"}

    def model_path(self, name: str) -> Path | None:
        """Absolute path of a model listed under `models:` (e.g. settings.model_path("face_detector"))."""
        return resolve_path(getattr(self.models, name))


def read_seats_file(path: str | Path | None) -> list[SeatConfig]:
    """Seats from a seat-layout YAML file ({"seats": [...]}); [] when there is no file."""
    p = resolve_path(path)
    if p is None or not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    seats = [SeatConfig.model_validate(s) for s in data.get("seats") or []]
    ExamSettings(seats=seats)  # same checks as settings.yaml (e.g. unique names)
    return seats


def write_seats_file(seats: list[SeatConfig], path: str | Path) -> Path:
    """Save a seat layout. It replaces the whole file; settings.yaml is never rewritten."""
    ExamSettings(seats=seats)  # refuse to save a layout that would not load again
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {"seats": [{"name": s.name, "points": [[round(x, 4), round(y, 4)] for x, y in s.points]}
                      for s in seats]}
    header = ("# Exam seat layout (fractions of the camera image). Saved by the dashboard's seat editor\n"
              "# or by scripts/make_seat_grid.py --save. Row A is the top of the image.\n")
    p.write_text(header + yaml.safe_dump(body, sort_keys=False, default_flow_style=None), encoding="utf-8")
    return p


def load_settings(path: str | Path | None = None) -> Settings:
    """Read .env and the YAML settings file and return validated settings."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg = Path(path or os.getenv("SHR_CONFIG") or DEFAULT_CONFIG_PATH)
    if not cfg.is_absolute():
        cfg = PROJECT_ROOT / cfg
    data: dict = {}
    if cfg.exists():
        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    settings = Settings.model_validate(data)
    if not settings.exam.seats:
        settings.exam.seats = read_seats_file(settings.exam.seats_file)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings for the whole process (call get_settings.cache_clear() to reload)."""
    return load_settings()
