"""Build a ready-to-run live session: pipeline + background database writer.

    with LiveSession(settings, services, PipelineOptions(), session_id=3) as live:
        result = live.process(frame)
"""

from __future__ import annotations

import numpy as np

from shr.config import Settings, resolve_path
from shr.pipeline.pipeline import FrameResult, Pipeline, PipelineOptions
from shr.pipeline.writer import EventWriter


class LiveSession:
    def __init__(self, settings: Settings, services, options: PipelineOptions | None = None,
                 session_id: int | None = None, **components) -> None:
        options = options or PipelineOptions()
        templates = services.students.gallery_templates() if options.face else []
        self.writer = EventWriter(services, resolve_path(settings.privacy.snapshot_dir)).start()
        try:
            self.pipeline = Pipeline(settings, options, session_id=session_id, sink=self.writer.submit,
                                     gallery_templates=templates, **components)
        except Exception:
            self.writer.stop()
            raise
        self.services = services

    @property
    def warnings(self) -> list[str]:
        return self.pipeline.warnings

    def process(self, frame: np.ndarray) -> FrameResult:
        return self.pipeline.process(frame)

    def reload_faces(self) -> None:
        self.pipeline.reload_gallery(self.services.students.gallery_templates())

    def close(self) -> None:
        try:
            self.pipeline.close()
        finally:
            self.writer.stop()

    def __enter__(self) -> LiveSession:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
