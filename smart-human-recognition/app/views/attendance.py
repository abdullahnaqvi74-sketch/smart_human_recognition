"""Attendance: create, open and close sessions; view, correct and export records (Phase 5)."""

from __future__ import annotations

from datetime import date, datetime, time

import pandas as pd
import streamlit as st

from shr.services.attendance import STATUSES
from shr.ui.common import (
    SESSION_BADGE,
    STATUS_BADGE,
    STATUS_COLOURS,
    fmt_dt,
    get_services,
    has_role,
    page_header,
    require_role,
    session_label,
    settings,
    show_table,
)

user = require_role("viewer")
services = get_services()
cfg = settings()
can_run = has_role(user, "reviewer")
is_admin = has_role(user, "admin")

page_header("Attendance", "Create and run class sessions, then view, correct and export the records.")


@st.dialog("New session", icon=":material/add_circle:")
def new_session_dialog() -> None:
    with st.form("new_session", border=False):
        name = st.text_input("Session name", placeholder="Machine Learning - Week 5")
        c1, c2 = st.columns(2)
        room = c1.text_input("Room")
        group = c2.selectbox("Group (roster)", [""] + services.students.groups(),
                             format_func=lambda g: g or "All students")
        d1, d2, d3 = st.columns(3)
        day = d1.date_input("Date", value=date.today())
        start = d2.time_input("Start", value=time(9, 0))
        end = d3.time_input("End", value=time(11, 0))
        late = st.slider("Late after (minutes)", 0, 120, cfg.attendance.late_after_minutes)
        if st.form_submit_button("Create session", type="primary", width="stretch"):
            try:
                services.attendance.create_session(
                    name, datetime.combine(day, start), datetime.combine(day, end), room, group or None,
                    int(late), user["id"])
                st.toast("Session created. Open it when the class starts.", icon=":material/event_available:")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


tab_sessions, tab_records = st.tabs([":material/event: Sessions", ":material/checklist: Records"])

with tab_sessions:
    sessions = services.attendance.list_sessions()
    by_status = pd.Series([s["status"] for s in sessions]).value_counts() if sessions else pd.Series(dtype=int)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("All sessions", len(sessions), border=True, icon=":material/event:")
    m2.metric("Scheduled", int(by_status.get("scheduled", 0)), border=True, icon=":material/schedule:")
    m3.metric("Open", int(by_status.get("open", 0)), border=True, icon=":material/radio_button_checked:")
    m4.metric("Closed", int(by_status.get("closed", 0)), border=True, icon=":material/lock:")

    bar_l, bar_r = st.columns([3, 1], vertical_alignment="bottom")
    show = bar_l.segmented_control("Show", ["All", "scheduled", "open", "closed"], default="All",
                                   format_func=str.capitalize, key="sess_filter") or "All"
    if can_run and bar_r.button("New session", type="primary", icon=":material/add:", width="stretch"):
        new_session_dialog()

    listed = [s for s in sessions if show == "All" or s["status"] == show]
    if not listed:
        st.caption("No sessions yet." if not sessions else "No sessions with this status.")
    for s in listed[:12]:
        with st.container(border=True):
            info, act = st.columns([4, 1.2], vertical_alignment="center")
            when = (f"{s['scheduled_start']:%a %d %b · %H:%M}–{s['scheduled_end']:%H:%M}"
                    if s["scheduled_start"] and s["scheduled_end"] else fmt_dt(s["scheduled_start"]))
            info.markdown(f"{SESSION_BADGE.get(s['status'], s['status'])} **{s['name']}**  \n"
                          f":gray[:material/schedule: {when} · :material/meeting_room: {s['room'] or 'No room'} · "
                          f":material/group: {s['group'] or 'All students'}]")
            if not can_run or s["status"] == "closed":
                continue
            try:
                if s["status"] == "scheduled":
                    if act.button("Open", key=f"open_{s['id']}", type="primary", icon=":material/play_arrow:",
                                  width="stretch", help="Starts automatic (face) attendance for this session."):
                        services.attendance.open_session(s["id"], user["id"])
                        st.toast(f"{s['name']} is open.", icon=":material/play_arrow:")
                        st.rerun()
                else:
                    with act.popover("Close", icon=":material/stop:", width="stretch"):
                        st.caption("Closing marks every roster student without a record as absent.")
                        if st.button("Close session", key=f"close_{s['id']}", type="primary"):
                            n = services.attendance.close_session(s["id"], user["id"])
                            st.toast(f"Session closed. {n} students marked absent.", icon=":material/stop:")
                            st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if len(listed) > 12:
        with st.expander(f"All {len(listed)} sessions as a table", icon=":material/table_rows:"):
            show_table(pd.DataFrame(listed)[["id", "name", "room", "group", "scheduled_start", "scheduled_end",
                                             "status", "opened_at", "closed_at"]], "")

with tab_records:
    sessions = services.attendance.list_sessions()
    if not sessions:
        st.caption("No sessions yet.")
    else:
        labels = {s["id"]: session_label(s) for s in sessions}
        sid = st.selectbox("Session", list(labels), format_func=labels.get, key="records_session")
        df = services.attendance.records(sid)
        counts = df["status"].value_counts().to_dict() if not df.empty else {}
        cols = st.columns(5)
        for col, key in zip(cols, ["present", "late", "absent", "excused", "not seen yet"], strict=True):
            col.metric(key.capitalize(), counts.get(key, 0), border=True)
        total = sum(counts.values())
        if total:
            # One thin bar split by status: a quick visual of the whole roster.
            segs = "".join(
                f"<div title='{k}: {counts[k]}' style='flex:{counts[k]};background:{c}'></div>"
                for k, c in STATUS_COLOURS.items() if counts.get(k))
            st.markdown(f"<div style='display:flex;height:10px;border-radius:6px;overflow:hidden;gap:2px;"
                        f"margin:2px 0 14px'>{segs}</div>", unsafe_allow_html=True)

        f1, f2 = st.columns([2, 1])
        picked = f1.pills("Status", list(STATUS_BADGE), selection_mode="multi", format_func=str.capitalize,
                          key="rec_status")
        query = f2.text_input("Search", placeholder="Name, code or group", key="rec_search").strip().lower()
        view = df
        if picked:
            view = view[view["status"].isin(picked)]
        if query:
            hay = (view["name"].fillna("") + " " + view["student_code"].fillna("") + " "
                   + view["group"].fillna("")).str.lower()
            view = view[hay.str.contains(query, regex=False)]
        view = view.reset_index(drop=True)

        selected_student = None
        if view.empty:
            st.caption("No students on this roster yet." if df.empty else "No students match these filters.")
        else:
            if is_admin:
                st.caption("Tip: click a row to correct that student's record below.")
            event = st.dataframe(
                view.drop(columns=["student_id"]), hide_index=True, key="records_table",
                on_select="rerun" if is_admin else "ignore", selection_mode="single-row",
                column_config={
                    "status": st.column_config.TextColumn("Status"),
                    "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0,
                                                                  format="%.2f"),
                    "corrected": st.column_config.CheckboxColumn("Corrected"),
                    "first_seen_at": st.column_config.DatetimeColumn("First seen", format="HH:mm:ss"),
                })
            rows = event["selection"]["rows"] if is_admin and event and "selection" in event else []
            if rows:
                selected_student = int(view.iloc[rows[0]]["student_id"])

        c1, c2, _ = st.columns([1, 1, 2])
        c1.download_button("Download CSV", services.attendance.export_csv(sid), f"attendance_session_{sid}.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        c2.download_button("Download Excel", services.attendance.export_excel(sid), f"attendance_session_{sid}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           icon=":material/table_view:", width="stretch")

        if is_admin and not df.empty:
            with st.container(border=True):
                st.markdown("#### :material/edit: Correct a record")
                st.caption("Every correction needs a reason and is written to the audit log.")
                with st.form("correct", border=False):
                    people = {int(r.student_id): f"{r.name} ({r.student_code}) - now {r.status}"
                              for r in df.itertuples()}
                    ids = list(people)
                    index = ids.index(selected_student) if selected_student in ids else 0
                    c1, c2 = st.columns(2)
                    student = c1.selectbox("Student", ids, index=index, format_func=people.get)
                    status = c2.selectbox("New status", STATUSES, format_func=str.capitalize)
                    reason = st.text_input("Reason", placeholder="e.g. arrived before the camera started")
                    if st.form_submit_button("Save correction", type="primary"):
                        try:
                            services.attendance.correct(sid, student, status, reason, user["id"])
                            st.toast("Correction saved.", icon=":material/check:")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
        elif not is_admin:
            st.caption("Only administrators can correct records. Students can challenge a record through you.")

st.caption("Times are local. The data-retention clean-up does not delete attendance records; "
           "they follow your institution's record-keeping rules.")
