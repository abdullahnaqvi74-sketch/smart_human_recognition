"""Overview: key numbers, recent attendance at a glance, open sessions and a system check (Phase 10)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shr.config import resolve_path
from shr.security.crypto import MissingKeyError
from shr.ui.common import (
    PRIORITY_ICON,
    SESSION_BADGE,
    STATUS_COLOURS,
    fmt_dt,
    get_services,
    go_button,
    has_role,
    hero,
    indicator_icon,
    indicator_label,
    require_role,
    review_notice,
    settings,
    show_table,
    style_fig,
)

user = require_role("viewer")
services = get_services()
cfg = settings()
is_reviewer = has_role(user, "reviewer")
is_admin = has_role(user, "admin")

hour = datetime.now().hour
greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
open_sessions = services.attendance.open_sessions()
chips = [date.today().strftime("%A %d %B %Y"),
         f"{len(open_sessions)} session{'s' if len(open_sessions) != 1 else ''} open",
         f"Signed in as {user['role']}"]
hero(f"{greeting}, {user['username']}", "Attendance, review items and system health in one place.", chips)

# ---- Quick actions -------------------------------------------------------------------------------
actions = [("Attendance", "attendance", ":material/how_to_reg:", True),
           ("Live view", "live", ":material/videocam:", is_reviewer),
           ("Review queue", "review", ":material/fact_check:", is_reviewer),
           ("Reports", "reports", ":material/summarize:", True),
           ("Enrol a face", "enrol", ":material/face:", is_admin)]
actions = [a for a in actions if a[3]]
for col, (label, page, icon, _) in zip(st.columns(len(actions)), actions, strict=True):
    with col:
        go_button(label, page, icon=icon, width="stretch")
st.space("small")


def session_rate(df: pd.DataFrame) -> float | None:
    """Share of the roster present or late, ignoring excused students."""
    if df.empty:
        return None
    counts = df["status"].value_counts()
    counted = len(df) - counts.get("excused", 0)
    return None if counted <= 0 else 100 * (counts.get("present", 0) + counts.get("late", 0)) / counted


# ---- Key numbers (refresh on their own while auto-refresh is on) ---------------------------------
def key_numbers() -> None:
    students = services.students.list()
    pending = services.alerts.pending_counts()
    with_templates = sum(1 for s in students if s["templates"] > 0)
    recent = services.attendance.list_sessions(limit=10)
    rates = [r for r in (session_rate(services.attendance.records(s["id"])) for s in reversed(recent))
             if r is not None]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enrolled students", len(students), border=True, icon=":material/groups:",
              delta=f"{len(students) - with_templates} without a face template" if len(students) > with_templates
              else None, delta_color="off", delta_arrow="off")
    c2.metric("Attendance (latest session)", f"{rates[-1]:.0f}%" if rates else "-", border=True,
              icon=":material/how_to_reg:",
              delta=f"{rates[-1] - rates[-2]:+.0f} pts vs previous" if len(rates) > 1 else None,
              chart_data=rates if len(rates) > 1 else None, chart_type="area")
    c3.metric("Open sessions", len(services.attendance.open_sessions()), border=True,
              icon=":material/event_available:")
    c4.metric("Pending review items", sum(pending.values()), border=True, icon=":material/flag:",
              delta=f"{pending.get('high', 0)} high priority" if pending.get("high") else None,
              delta_color="off", delta_arrow="off",
              help=", ".join(f"{k}: {v}" for k, v in pending.items()) or "none")


auto = st.toggle("Auto-refresh every 15 s", key="overview_auto",
                 help="Keeps the numbers above current while a session is running.")
if auto:
    st.fragment(run_every="15s")(key_numbers)()
else:
    key_numbers()

students_now = services.students.list()
recent = services.attendance.list_sessions(limit=8)

# ---- Getting started (only until the basics exist) -----------------------------------------------
if not students_now or not recent:
    with st.container(border=True):
        st.markdown("#### :material/rocket_launch: Getting started")
        steps = [
            (bool(students_now), "Add students with their consent", "Administration → Face enrolment"),
            (any(s["templates"] for s in students_now), "Capture face templates", "Administration → Face enrolment"),
            (bool(recent), "Create a session and open it", "Records → Attendance"),
            (bool(open_sessions), "Start the camera", "Monitor → Live view"),
        ]
        st.progress(sum(d for d, *_ in steps) / len(steps), text=f"{sum(d for d, *_ in steps)} of 4 done")
        for done, text, where in steps:
            icon = ":green[:material/check_circle:]" if done else ":gray[:material/radio_button_unchecked:]"
            st.markdown(f"{icon} **{text}** :gray[· {where}]")

# ---- Recent attendance chart (click a bar to see that roster) ------------------------------------
left, right = st.columns([1.6, 1])
with left, st.container(border=True):
    st.markdown("#### Attendance in recent sessions")
    rows, label_to_id = [], {}
    for s in reversed(recent):
        counts = services.attendance.records(s["id"])["status"].value_counts()
        label = f"{s['name']} · {s['scheduled_start']:%d %b %H:%M}" if s["scheduled_start"] else s["name"]
        label_to_id[label] = s["id"]
        for status, n in counts.items():
            rows.append({"session": label, "status": status, "count": int(n)})
    if rows:
        st.caption("Click a bar to see who was in that session.")
        df = pd.DataFrame(rows)
        fig = go.Figure()
        for status, colour in STATUS_COLOURS.items():
            part = df[df["status"] == status]
            if not part.empty:
                fig.add_bar(y=part["session"], x=part["count"], name=status.capitalize(),
                            orientation="h", marker_color=colour,
                            hovertemplate="%{y}<br>" + status + ": %{x}<extra></extra>")
        fig.update_layout(barmode="stack", bargap=0.35, clickmode="event+select")
        fig.update_xaxes(title_text="Students")
        event = st.plotly_chart(style_fig(fig, height=80 + 42 * df["session"].nunique()), width="stretch",
                                on_select="rerun", selection_mode="points", key="recent_chart")
        points = list(event["selection"]["points"]) if event and "selection" in event else []
        if points:
            picked = points[0].get("y")
            sid = label_to_id.get(picked)
            if sid is not None:
                roster = services.attendance.records(sid)
                st.markdown(f"**{picked}**")
                view = roster[["student_code", "name", "status", "first_seen_at"]].copy()
                if not cfg.processing.show_names:
                    view = view.drop(columns=["name"])
                view["status"] = view["status"].str.capitalize()
                show_table(view, "No students on this roster.")
    else:
        st.caption("No sessions with attendance yet. Create one on the Attendance page.")

with right:
    with st.container(border=True):
        st.markdown("#### Open sessions")
        if open_sessions:
            for s in open_sessions:
                roster = services.attendance.records(s["id"])
                seen = int(roster["status"].isin(["present", "late"]).sum())
                st.markdown(f"{SESSION_BADGE['open']} **{s['name']}**  \n"
                            f":gray[{s['room'] or 'No room'} · started {fmt_dt(s['opened_at'] or s['scheduled_start'])}]")
                if len(roster):
                    st.progress(seen / len(roster), text=f"{seen} of {len(roster)} recognised so far")
        else:
            st.caption("No session is open. Open one on the Attendance page to record attendance.")
    with st.container(border=True):
        st.markdown("#### Latest review items")
        items = services.alerts.list(status="pending", limit=5)
        if items:
            review_notice()
            for a in items:
                st.markdown(f"{indicator_icon(a['alert_type'])} **{indicator_label(a['alert_type'])}** "
                            f"{PRIORITY_ICON.get(a['priority'], a['priority'])}  \n"
                            f":gray[{fmt_dt(a['created_at'])}]")
            if is_reviewer:
                go_button("Open the review queue", "review", icon=":material/arrow_forward:", type="tertiary")
        else:
            st.caption("Nothing waiting for review.")

# ---- This week's indicators + zone events + system check -----------------------------------------
left, right = st.columns([1.6, 1])
with left:
    with st.container(border=True):
        st.markdown("#### Review items in the last 7 days")
        week = services.alerts.dataframe(datetime.combine(date.today() - timedelta(days=6), time.min))
        if week.empty:
            st.caption("No review items in the last 7 days.")
        else:
            week["day"] = pd.to_datetime(week["created_at"]).dt.date
            week["indicator"] = week["alert_type"].map(indicator_label)
            daily = week.groupby(["day", "indicator"]).size().reset_index(name="items")
            fig = go.Figure()
            for name, part in daily.groupby("indicator"):
                fig.add_bar(x=part["day"], y=part["items"], name=name)
            fig.update_layout(barmode="stack", bargap=0.4)
            fig.update_yaxes(title_text="Items")
            st.plotly_chart(style_fig(fig, height=280), width="stretch")
    with st.container(border=True):
        st.markdown("#### Today's zone events")
        zones = services.zones.dataframe(start=datetime.combine(date.today(), time.min)).head(10)
        show_table(zones.drop(columns=["id"], errors="ignore"), "No zone events today.")

with right, st.container(border=True):
    st.markdown("#### System check")
    checks = []
    for key, label in [("person_detector", "Person detector (YOLO)"),
                       ("face_detector", "Face detector (YuNet)"),
                       ("face_recognizer", "Face recogniser (SFace)"),
                       ("pose_landmarker", "Pose landmarker (MediaPipe)"),
                       ("activity_classifier", "Activity classifier")]:
        path = resolve_path(getattr(cfg.models, key))
        ok = path is not None and path.exists()
        hint = "" if ok else ("auto-downloads on first run" if key == "person_detector"
                              else "optional - record real clips, then run scripts/train_activity.py"
                              if key == "activity_classifier" else "run scripts/download_models.py")
        checks.append((ok, label, hint, key == "activity_classifier"))
    try:
        services.cipher()
        checks.append((True, "Template encryption key", "", False))
    except MissingKeyError:
        checks.append((False, "Template encryption key", "run scripts/setup_project.py", False))
    required = [c for c in checks if not c[3]]
    ready = sum(c[0] for c in required)
    st.progress(ready / len(required), text=f"{ready} of {len(required)} required components ready")
    for ok, label, hint, optional in checks:
        badge = (":green-badge[:material/check: Ready]" if ok else
                 ":gray-badge[:material/schedule: Optional]" if optional else
                 ":orange-badge[:material/warning: Missing]")
        st.markdown(f"{badge} {label}" + (f"  \n:gray[{hint}]" if hint else ""))
    st.caption(f"Database: `{cfg.database_url.split('///')[0]}///...` · Zones configured: {len(cfg.zones)}")
