"""Summary reports, Excel export and the printable exam review report."""

from __future__ import annotations

import html
import io
from datetime import date, datetime, time, timedelta

import pandas as pd
from sqlalchemy import select

from shr.alerts.labels import indicator_label
from shr.db import AttendanceRecord, ClassSession, Database, Student
from shr.db.models import now_local
from shr.services.alerts import AlertService
from shr.services.logs import ActivityService, ZoneService

REVIEW_WORDS = {"pending": "Not yet reviewed", "dismissed": "Dismissed - nothing of concern",
                "noted": "Note added", "resolved": "Resolved"}

_REPORT_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;color:#0f1f1d;margin:32px;font-size:13px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:24px 0 8px}
.muted{color:#5b6b68} .notice{border-left:4px solid #0d7a6f;background:#f2f6f5;padding:10px 14px;margin:14px 0}
.warn{border-left:4px solid #d1495b;background:#fbeef0;padding:10px 14px;margin:14px 0}
table{border-collapse:collapse;width:100%} th,td{border:1px solid #dbe4e2;padding:6px 8px;text-align:left;
vertical-align:top} th{background:#f2f6f5} .sign td{border:none;padding:18px 8px 4px}
.line{border-bottom:1px solid #0f1f1d;display:inline-block;min-width:220px}
@media print{body{margin:12mm} .noprint{display:none}}
"""


def _text(value) -> str:
    """'' for None or a pandas NaN (empty cells come back as NaN), otherwise str(value)."""
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def person_label(row, show_names: bool) -> str:
    """Who a review item is about, in words. A camera label (track ID) is never treated as an identity."""
    if row.get("student_id") is not None and not pd.isna(row.get("student_id")):
        return str(row["person"]) if show_names and row.get("person") else "Registered student"
    track = row.get("track_id")
    return "Unidentified person" + (f" (camera label {int(track)})" if track is not None and not pd.isna(track)
                                    else "")


def _range(start: date, end: date) -> tuple[datetime, datetime]:
    return datetime.combine(start, time.min), datetime.combine(end + timedelta(days=1), time.min)


class ReportService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def attendance_summary(self, start: date, end: date) -> pd.DataFrame:
        lo, hi = _range(start, end)
        cols = ["student_code", "name", "sessions", "present", "late", "absent", "excused", "attendance_rate_%"]
        with self.db.session() as s:
            rows = s.execute(
                select(Student.student_code, Student.full_name, AttendanceRecord.status)
                .join(AttendanceRecord, AttendanceRecord.student_id == Student.id)
                .join(ClassSession, AttendanceRecord.session_id == ClassSession.id)
                .where(ClassSession.scheduled_start >= lo, ClassSession.scheduled_start < hi)
            ).all()
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=["student_code", "name", "status"])
        table = df.pivot_table(index=["student_code", "name"], columns="status", aggfunc="size", fill_value=0)
        for c in ("present", "late", "absent", "excused"):
            if c not in table.columns:
                table[c] = 0
        table = table[["present", "late", "absent", "excused"]].reset_index()
        table.columns.name = None
        table["sessions"] = table[["present", "late", "absent", "excused"]].sum(axis=1)
        counted = (table["sessions"] - table["excused"]).clip(lower=1)
        table["attendance_rate_%"] = ((table["present"] + table["late"]) / counted * 100).round(1)
        return table[cols].sort_values("name").reset_index(drop=True)

    def alert_summary(self, start: date, end: date) -> pd.DataFrame:
        lo, hi = _range(start, end)
        df = AlertService(self.db).dataframe(lo, hi)
        if df.empty:
            return pd.DataFrame(columns=["alert_type", "priority", "status", "count"])
        return df.groupby(["alert_type", "priority", "status"]).size().reset_index(name="count")

    def activity_summary(self, start: date, end: date) -> pd.DataFrame:
        lo, hi = _range(start, end)
        df = ActivityService(self.db).dataframe(lo, hi)
        if df.empty:
            return pd.DataFrame(columns=["activity", "minutes", "segments"])
        out = df.groupby("activity").agg(minutes=("seconds", "sum"), segments=("id", "count")).reset_index()
        out["minutes"] = (out["minutes"] / 60).round(1)
        return out.sort_values("minutes", ascending=False)

    def excel_report(self, start: date, end: date) -> bytes:
        lo, hi = _range(start, end)
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            self.attendance_summary(start, end).to_excel(xw, sheet_name="Attendance summary", index=False)
            self.alert_summary(start, end).to_excel(xw, sheet_name="Review items", index=False)
            self.activity_summary(start, end).to_excel(xw, sheet_name="Activity", index=False)
            ZoneService(self.db).dataframe(lo, hi).to_excel(xw, sheet_name="Zone events", index=False)
        return buf.getvalue()

    def exam_report_html(self, session_id: int, show_names: bool = True) -> str:
        """A printable record of every review item in one session and what the reviewer decided.

        It lists observations and decisions only. It contains no images and no conclusions: the
        invigilator signs to say the items were reviewed, not that anything happened.
        """
        with self.db.session() as s:
            c = s.get(ClassSession, session_id)
            if c is None:
                raise ValueError("Session not found.")
            name, room, start, end = c.name, c.room, c.scheduled_start, c.scheduled_end
        items = AlertService(self.db).session_dataframe(session_id)
        e = html.escape

        def when(v) -> str:
            return v.strftime("%d %b %Y %H:%M") if isinstance(v, datetime) else "-"

        pending = int((items["status"] == "pending").sum()) if not items.empty else 0
        parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Exam review report - {e(name)}"
                 f"</title><style>{_REPORT_CSS}</style></head><body>",
                 f"<h1>Exam review report</h1><div class='muted'>{e(name)}"
                 f"{' &middot; ' + e(room) if room else ''} &middot; {when(start)}"
                 f"{' &ndash; ' + end.strftime('%H:%M') if end else ''}"
                 f" &middot; generated {when(now_local())}</div>",
                 "<div class='notice'><b>These items are prompts to look, not evidence.</b> Each one records what "
                 "the camera observed and for how long. Looking away, leaning, raising a hand or having hands out "
                 "of view all have innocent explanations. The system never decides misconduct; the decision "
                 "recorded below is the reviewer's.</div>"]
        if pending:
            parts.append(f"<div class='warn'><b>{pending} item{'s' if pending != 1 else ''} not yet reviewed.</b> "
                         "Review them in the dashboard before signing.</div>")

        parts.append("<h2>Summary</h2>")
        if items.empty:
            parts.append("<p>No items were flagged for review in this session.</p>")
        else:
            counts: dict[str, int] = {}
            for t in items["alert_type"]:
                for k in t.split("+"):
                    counts[k] = counts.get(k, 0) + 1
            people = {person_label(r, show_names) for r in items.to_dict("records")}
            parts.append(f"<p>{len(items)} review item{'s' if len(items) != 1 else ''} about {len(people)} "
                         f"{'person' if len(people) == 1 else 'people'}; {len(items) - pending} reviewed.</p>")
            parts.append("<table><tr><th>Observation</th><th>Times flagged</th></tr>"
                         + "".join(f"<tr><td>{e(indicator_label(k))}</td><td>{n}</td></tr>"
                                   for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))
                         + "</table>")
            parts.append("<h2>Items</h2><table><tr><th>#</th><th>Time</th><th>Person</th><th>Seat</th><th>Observed</th>"
                         "<th>Priority</th><th>Review decision</th><th>Reviewer note</th></tr>")
            for r in items.to_dict("records"):
                parts.append(
                    f"<tr><td>{r['id']}</td><td>{when(r['created_at'])}</td><td>{e(person_label(r, show_names))}</td>"
                    f"<td>{e(_text(r['seat']))}</td>"
                    f"<td>{e(indicator_label(r['alert_type']))}<br><span class='muted'>"
                    f"{'<br>'.join(e(x) for x in r['reasons'])}</span></td><td>{e(r['priority'].capitalize())}</td>"
                    f"<td>{e(REVIEW_WORDS.get(r['status'], r['status']))}</td>"
                    f"<td>{e(_text(r['reviewer_note']))}</td></tr>")
            parts.append("</table>")

        parts.append("<h2>Sign-off</h2><p>I have reviewed the items above. Any decision about a student is mine and "
                     "is based on my own observation, not on this system.</p><table class='sign'>"
                     "<tr><td>Invigilator name: <span class='line'></span></td>"
                     "<td>Signature: <span class='line'></span></td></tr>"
                     "<tr><td>Date: <span class='line'></span></td><td></td></tr></table>"
                     "<p class='noprint muted'>To save as PDF: press Ctrl+P and choose \"Save as PDF\".</p>"
                     "</body></html>")
        return "".join(parts)
