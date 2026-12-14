"""Match a face embedding against enrolled templates.

Three possible answers, so an uncertain match is never treated as a match:
    match         score >= match_threshold and clearly better than the next student
    needs_review  score >= review_threshold (or a close second student)
    unknown       anything lower
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class MatchDecision:
    status: Literal["match", "needs_review", "unknown"]
    student_id: int | None
    score: float
    second_score: float = -1.0


class FaceGallery:
    def __init__(self, match_threshold: float, review_threshold: float, min_margin: float = 0.0) -> None:
        self.match_threshold = match_threshold
        self.review_threshold = review_threshold
        self.min_margin = min_margin
        self._embs = np.zeros((0, 0), dtype=np.float32)
        self._ids = np.zeros(0, dtype=int)
        self.names: dict[int, str] = {}

    def load(self, templates: Iterable[tuple[int, str, np.ndarray]]) -> None:
        """templates: (student_id, display name, embedding) for every stored template."""
        ids, embs = [], []
        self.names = {}
        for sid, name, emb in templates:
            v = np.asarray(emb, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            if n == 0:
                continue
            ids.append(int(sid))
            embs.append(v / n)
            self.names[int(sid)] = name
        self._ids = np.array(ids, dtype=int)
        self._embs = np.stack(embs) if embs else np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return int(len(self._ids))

    @property
    def student_count(self) -> int:
        return len(self.names)

    def match(self, embedding: np.ndarray) -> MatchDecision:
        if len(self) == 0:
            return MatchDecision("unknown", None, 0.0)
        e = np.asarray(embedding, dtype=np.float32).reshape(-1)
        e = e / (np.linalg.norm(e) + 1e-9)
        sims = self._embs @ e
        best: dict[int, float] = {}
        for sid, s in zip(self._ids.tolist(), sims.tolist(), strict=True):
            if s > best.get(sid, -2.0):
                best[sid] = s
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        sid, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if top >= self.match_threshold and (top - second) >= self.min_margin:
            return MatchDecision("match", sid, float(top), float(second))
        if top >= self.review_threshold:
            return MatchDecision("needs_review", sid, float(top), float(second))
        return MatchDecision("unknown", None, float(top), float(second))
