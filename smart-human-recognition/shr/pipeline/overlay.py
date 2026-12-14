"""Draw boxes, labels, skeletons and zones on the frame.

Colours follow the design: teal = registered and matched, amber = needs a
look (unknown face, watched object, alert), grey-blue = not identified yet.
OpenCV's built-in fonts only support plain ASCII text.
"""

from __future__ import annotations

import cv2
import numpy as np

from shr.config import Settings
from shr.pipeline.state import TrackState
from shr.pose.landmarks import SKELETON

TEAL = (117, 122, 11)      # #0b7a75 in BGR
AMBER = (10, 83, 168)      # #a8530a
RED = (40, 40, 200)
GREY = (144, 130, 107)     # #6b8290
WHITE = (255, 255, 255)
DARK = (42, 33, 19)        # #13212a
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label_lines(t: TrackState, settings: Settings) -> list[str]:
    lines = [f"person #{t.track_id}"]
    ident = t.identity
    if ident.status == "matched":
        name = t.student_name if settings.processing.show_names and t.student_name else "Registered student"
        lines.append(f"{name} - matched")
    elif ident.status == "pending":
        lines.append("Checking identity...")
    elif ident.status == "needs_review":
        lines.append("Unknown - needs review")
    elif ident.face_checked:
        lines.append("Unknown")
    if t.activity:
        lines.append(f"{t.activity} {t.activity_conf:.2f}")
    if t.watched_object is not None:
        lines.append(f"{t.watched_object.class_name} {t.watched_object.conf:.2f}")
    if t.restricted_zone:
        lines.append(f"in {t.restricted_zone}")
    if t.seat:
        lines.append(f"seat {t.seat}")
    if settings.processing.debug_overlay and t.head is not None:
        lines.append(f"head {t.head.label} yaw {t.head.yaw:+.2f} pitch {t.head.pitch:+.2f}")
    if settings.processing.debug_overlay and t.lean is not None:
        lines.append(f"lean {t.lean:+.2f}")
    if t.hand_raised:
        lines.append("hand raised")
    return lines


def _track_colour(t: TrackState, now: float) -> tuple[int, int, int]:
    if t.alert_priority and now < t.alert_until:
        return RED if t.alert_priority == "high" else AMBER
    if t.identity.status == "matched":
        return TEAL
    if t.identity.status == "needs_review" or t.watched_object is not None or t.restricted_zone:
        return AMBER
    return GREY


def draw_text_block(img: np.ndarray, x: int, y: int, lines: list[str], colour, scale: float = 0.5,
                    above: bool = True) -> None:
    """Stacked labels with a solid background, like the tags in the design."""
    pad, gap = 4, 2
    sizes = [cv2.getTextSize(s, FONT, scale, 1)[0] for s in lines]
    line_h = max((h for _, h in sizes), default=10) + 2 * pad
    total = len(lines) * (line_h + gap)
    top = y - total if above else y
    if top < 0:
        top = y if above else 0
    for i, (text, (tw, _)) in enumerate(zip(lines, sizes, strict=True)):
        y0 = top + i * (line_h + gap)
        cv2.rectangle(img, (x, y0), (x + tw + 2 * pad, y0 + line_h), colour, -1)
        cv2.putText(img, text, (x + pad, y0 + line_h - pad - 1), FONT, scale, WHITE, 1, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, lm: np.ndarray, colour, min_visibility: float = 0.5) -> None:
    for a, b in SKELETON:
        if lm[a, 3] >= min_visibility and lm[b, 3] >= min_visibility:
            cv2.line(img, (int(lm[a, 0]), int(lm[a, 1])), (int(lm[b, 0]), int(lm[b, 1])), colour, 2, cv2.LINE_AA)
    for x, y, _, v in lm:
        if v >= min_visibility:
            cv2.circle(img, (int(x), int(y)), 3, WHITE, -1, cv2.LINE_AA)


def draw_zones(img: np.ndarray, zones) -> None:
    h, w = img.shape[:2]
    for z in zones:
        pts = np.array([[int(x * w), int(y * h)] for x, y in z.points], dtype=np.int32)
        colour = RED if z.restricted else TEAL
        if z.type == "line":
            cv2.line(img, tuple(pts[0]), tuple(pts[1]), colour, 2, cv2.LINE_AA)
        else:
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], colour)
            cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
            cv2.polylines(img, [pts], True, colour, 2, cv2.LINE_AA)
        cv2.putText(img, z.name, (int(pts[0][0]) + 4, int(pts[0][1]) + 16), FONT, 0.5, colour, 1, cv2.LINE_AA)


def draw_seats(img: np.ndarray, seats) -> None:
    """Seat outlines with their names: teal when someone is in the seat, grey when it is empty."""
    h, w = img.shape[:2]
    for s in seats:
        pts = np.array([[int(x * w), int(y * h)] for x, y in s.points], dtype=np.int32)
        colour = TEAL if getattr(s, "occupied", False) else GREY  # a plain SeatConfig has no occupant
        cv2.polylines(img, [pts], True, colour, 1, cv2.LINE_AA)
        cv2.putText(img, s.name, (int(pts[0][0]) + 4, int(pts[0][1]) + 14), FONT, 0.45, colour, 1, cv2.LINE_AA)


def draw_result(frame: np.ndarray, result, settings: Settings, show_skeleton: bool = True,
                show_zones: bool = True) -> np.ndarray:
    img = frame.copy()
    if show_zones and result.zones:
        draw_zones(img, result.zones)
    if show_zones and getattr(result, "seats", None):
        draw_seats(img, result.seats)
    for obj in result.objects:
        x1, y1, x2, y2 = (int(v) for v in obj.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), AMBER, 2)
    for t in result.tracks:
        colour = _track_colour(t, result.timestamp)
        x1, y1, x2, y2 = (int(v) for v in t.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        if show_skeleton and t.landmarks is not None:
            draw_skeleton(img, t.landmarks, colour)
        draw_text_block(img, x1, y1 - 2, _label_lines(t, settings), colour)

    hud = [f"FPS {result.fps:4.1f}   people {len(result.tracks)}",
           "attendance session ON" if result.session_id else "no attendance session"]
    if settings.processing.debug_overlay and result.timings:
        hud.append("  ".join(f"{k} {v:.0f}ms" for k, v in result.timings.items()))
    draw_text_block(img, 8, 8, hud, DARK, scale=0.55, above=False)
    return img
