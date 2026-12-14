"""Stop the activity label from flickering between frames."""

from __future__ import annotations

from collections import Counter, deque


class LabelSmoother:
    """Majority vote over the last k predictions. Low-confidence predictions count as "uncertain"."""

    def __init__(self, k: int = 3, min_confidence: float = 0.5) -> None:
        self.min_confidence = min_confidence
        self._history: deque[tuple[str, float]] = deque(maxlen=max(1, k))

    def update(self, label: str, confidence: float) -> tuple[str, float]:
        if confidence < self.min_confidence:
            label = "uncertain"
        self._history.append((label, confidence))
        counts = Counter(lbl for lbl, _ in self._history)
        top = max(counts.values())
        tied = {lbl for lbl, c in counts.items() if c == top}
        best = next(lbl for lbl, _ in reversed(self._history) if lbl in tied)  # ties: most recent wins
        confs = [c for lbl, c in self._history if lbl == best]
        return best, float(sum(confs) / len(confs))

    def reset(self) -> None:
        self._history.clear()
