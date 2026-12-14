"""Person detection and tracking with YOLO + ByteTrack (Phase 3), plus object detection (Phase 8).

One YOLO call per frame finds both people and watched objects (for example
"cell phone", which is a COCO class), so no extra model is needed at first.
If you fine-tune your own phone detector, set `models.object_detector` and it
runs as a second model every few frames.

Tracking IDs are temporary labels. They are never treated as identities;
identity only comes from face matching.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shr.config import Settings, resolve_path

log = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: np.ndarray          # [x1, y1, x2, y2] in frame pixels
    conf: float
    class_id: int
    class_name: str
    track_id: int | None = None


def _weights(path: str) -> str:
    """Use the local file if it exists; otherwise give Ultralytics the bare name so it can download it."""
    p = resolve_path(path)
    if p is not None and p.exists():
        return str(p)
    log.info("Model %s not found locally; Ultralytics will download %s", path, Path(path).name)
    return Path(path).name


def _class_ids(names: dict[int, str], wanted: list[str]) -> list[int]:
    lookup = {n.lower(): i for i, n in names.items()}
    ids = []
    for name in wanted:
        if name.lower() in lookup:
            ids.append(lookup[name.lower()])
        else:
            log.warning("Object class %r is not known by the detector. Known classes: %s", name, list(names.values()))
    return ids


def _parse(result, names: dict[int, str]) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
    return [
        Detection(bbox=xyxy[i], conf=float(conf[i]), class_id=int(cls[i]), class_name=names.get(int(cls[i]), str(cls[i])),
                  track_id=None if ids[i] is None else int(ids[i]))
        for i in range(len(xyxy))
    ]


class PersonObjectTracker:
    def __init__(self, settings: Settings) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on installation
            raise ImportError("Ultralytics is not installed. Run: pip install ultralytics") from exc
        self._YOLO = YOLO
        self.settings = settings
        self.model = YOLO(_weights(settings.models.person_detector))
        self.names: dict[int, str] = dict(self.model.names)
        person = _class_ids(self.names, ["person"])
        if not person:
            raise ValueError("The person detector has no 'person' class. Use a COCO model such as yolo11n.pt.")
        self.person_class = person[0]

        self.obj_model = None
        self.obj_names = self.names
        if settings.models.object_detector:
            self.obj_model = YOLO(_weights(settings.models.object_detector))
            self.obj_names = dict(self.obj_model.names)
        self.object_class_ids = _class_ids(self.obj_names, settings.detection.object_classes)
        self._frame = 0
        self._last_objects: list[Detection] = []

    def _common_kwargs(self) -> dict:
        kw = {"imgsz": self.settings.processing.inference_size, "verbose": False}
        if self.settings.models.device:
            kw["device"] = self.settings.models.device
        return kw

    def update(self, frame: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Return (tracked people, detected watched objects) for one frame."""
        d = self.settings.detection
        shared = self.obj_model is None
        classes = [self.person_class] + (self.object_class_ids if shared else [])
        conf = min(d.person_conf, d.object_conf) if shared and self.object_class_ids else d.person_conf

        results = self.model.track(
            frame, persist=True, tracker=self.settings.models.tracker, classes=classes, conf=conf,
            **self._common_kwargs(),
        )
        detections = _parse(results[0], self.names)
        persons = [x for x in detections
                   if x.class_id == self.person_class and x.conf >= d.person_conf and x.track_id is not None]

        if shared:
            objects = [x for x in detections if x.class_id in self.object_class_ids and x.conf >= d.object_conf]
        else:
            if self.object_class_ids and self._frame % d.object_every_n_frames == 0:
                res = self.obj_model.predict(frame, classes=self.object_class_ids, conf=d.object_conf,
                                             **self._common_kwargs())
                self._last_objects = _parse(res[0], self.obj_names)
            objects = self._last_objects
        self._frame += 1
        return persons, objects

    def reset(self) -> None:
        """Forget all tracks (start a fresh ByteTrack state)."""
        self.model = self._YOLO(_weights(self.settings.models.person_detector))
        self._frame = 0
        self._last_objects = []
