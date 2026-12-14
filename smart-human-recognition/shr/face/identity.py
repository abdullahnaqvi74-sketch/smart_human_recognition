"""Turn single face matches into a confirmed identity for a tracked person.

Rules (from the design: "a single uncertain face match never creates a final record"):
  * A track becomes "matched" only after N matches to the same student inside a time window.
  * Repeated uncertain readings put the track into "needs_review" and raise ONE review item.
  * Once matched, one weak reading does not undo it. If the same track then
    repeatedly matches a DIFFERENT student, the system stops guessing and asks a human.
  * A matched track is re-checked now and then (reverify_every_s) to save CPU.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from shr.face.gallery import MatchDecision


@dataclass
class TrackIdentity:
    status: str = "unknown"          # unknown | pending | matched | needs_review
    student_id: int | None = None    # confirmed student (matched) or best candidate (pending / needs_review)
    score: float = 0.0
    last_check: float = -1e12
    doubt: bool = False              # a matched track saw evidence for someone else -> check every face frame
    review_raised: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=40))

    @property
    def is_verified(self) -> bool:
        return self.status == "matched"

    @property
    def face_checked(self) -> bool:
        return len(self.history) > 0


@dataclass
class IdentityUpdate:
    newly_confirmed: bool = False
    review_needed: bool = False
    conflict: bool = False


class IdentityResolver:
    def __init__(self, confirmations_required: int = 3, window_s: float = 10.0, reverify_every_s: float = 30.0) -> None:
        self.n = confirmations_required
        self.window_s = window_s
        self.reverify_every_s = reverify_every_s

    def needs_check(self, ident: TrackIdentity, now: float) -> bool:
        if ident.status == "matched" and not ident.doubt:
            return now - ident.last_check >= self.reverify_every_s
        return True

    def observe(self, ident: TrackIdentity, decision: MatchDecision, now: float) -> IdentityUpdate:
        ident.last_check = now
        ident.history.append((now, decision.status, decision.student_id, decision.score))
        recent = [h for h in ident.history if now - h[0] <= self.window_s]
        upd = IdentityUpdate()

        # ---- already confirmed -------------------------------------------------
        if ident.status == "matched":
            if decision.status == "match" and decision.student_id == ident.student_id:
                ident.score = decision.score
                ident.doubt = False
            elif decision.student_id is not None and decision.student_id != ident.student_id:
                ident.doubt = True
                others = sum(1 for h in recent if h[1] == "match" and h[2] == decision.student_id)
                if others >= self.n:
                    ident.status = "needs_review"
                    ident.student_id = None
                    ident.doubt = False
                    upd.conflict = True
            return upd

        # ---- not confirmed yet ------------------------------------------------
        if decision.status == "match":
            same = sum(1 for h in recent if h[1] == "match" and h[2] == decision.student_id)
            ident.student_id = decision.student_id
            ident.score = decision.score
            if same >= self.n:
                ident.status = "matched"
                ident.doubt = False
                upd.newly_confirmed = True
            elif ident.status != "needs_review":
                ident.status = "pending"
            return upd

        if decision.status == "needs_review":
            uncertain = sum(1 for h in recent if h[1] in ("needs_review", "match"))
            ident.student_id = decision.student_id
            ident.score = decision.score
            if uncertain >= self.n:
                ident.status = "needs_review"
                if not ident.review_raised:
                    ident.review_raised = True
                    upd.review_needed = True
            elif ident.status != "needs_review":
                ident.status = "pending"
            return upd

        # decision.status == "unknown"
        ident.score = decision.score
        if ident.status != "needs_review" and not any(h[1] in ("match", "needs_review") for h in recent):
            ident.status = "unknown"
            ident.student_id = None
        return upd
