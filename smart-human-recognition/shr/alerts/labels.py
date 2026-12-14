"""Plain-English names for review-item indicators (Phase 9).

Shared by the dashboard and the printable reports, so both use the same words. Each name describes
what the camera observed, never what it means.
"""

from __future__ import annotations

INDICATOR_LABEL = {
    "object_visible": "Phone visible",
    "head_turned": "Head turned away",
    "head_down": "Looking down",
    "unrecognised_person": "Face not matched",
    "restricted_zone": "In restricted zone",
    "face_needs_review": "Face match needs checking",
    "identity_conflict": "Two people matched as one student",
    "hand_raised": "Hand raised",
    "leaning": "Leaning to one side",
    "hands_hidden": "Hands out of view",
    "close_person": "Another person very close",
    "seat_empty": "Seat left empty",
}


def indicator_label(alert_type: str) -> str:
    """'object_visible+head_down' -> 'Phone visible + Looking down'."""
    return " + ".join(INDICATOR_LABEL.get(p, p.replace("_", " ").capitalize()) for p in alert_type.split("+"))
