"""Exam view (Phase 9): everything flagged during one session, for the invigilator.

It gathers the review items of one session into a timeline, a per-person summary and a printable
sign-off report. It shows WHERE TO LOOK, never who did something wrong: each item is an observation
that a person reviews in the review queue.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shr.config import SeatConfig, get_settings, write_seats_file
from shr.services.reports import person_label
from shr.ui.common import (
    empty_state,
    get_services,
    go_button,
    has_role,
    indicator_label,
    page_header,
    require_role,
    review_notice,
    session_label,
    settings,
    style_fig,
)
from shr.zones.seats import grid_seats

user = require_role("reviewer")
services = get_services()
cfg = settings()

# Dashboard palette (see .streamlit/config.toml): amber = still to review, teal = reviewed.
# The two groups also use different marker shapes, so colour is never the only difference.
STATUS_COLOUR = {"Not yet reviewed": "#f2a541", "Reviewed": "#0d7a6f"}
STATUS_SYMBOL = {"Not yet reviewed": "diamond", "Reviewed": "circle"}
PRIORITY_ORDER = {"high": 3, "medium": 2, "low": 1}
# Seat map fills: the same amber/teal as the timeline, plus a neutral grey for "nothing flagged".
SEAT_STATE = {"Items to review": "#f2a541", "All reviewed": "#0d7a6f", "Nothing flagged": "#a9b8b5"}


def seat_map(seats, items: pd.DataFrame) -> go.Figure:
    """Seats drawn where they are in the camera image, filled by the review state of their items."""
    fig = go.Figure()
    shown: set[str] = set()
    for seat in seats:
        rows = items[items["seat"] == seat.name] if not items.empty else items
        todo = int((rows["status"] == "pending").sum()) if not rows.empty else 0
        state = "Items to review" if todo else "All reviewed" if len(rows) else "Nothing flagged"
        kinds = sorted({k for t in rows["alert_type"] for k in t.split("+")}) if not rows.empty else []
        xs = [p[0] for p in seat.points] + [seat.points[0][0]]
        ys = [p[1] for p in seat.points] + [seat.points[0][1]]
        hover = (f"<b>Seat {seat.name}</b><br>{len(rows)} item(s), {todo} to review"
                 + (f"<br>{', '.join(indicator_label(k) for k in kinds)}" if kinds else "") + "<extra></extra>")
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="lines", fillcolor=SEAT_STATE[state],
                                 opacity=0.85, line=dict(color="rgba(255,255,255,.95)", width=2),
                                 name=state, legendgroup=state, showlegend=state not in shown,
                                 hoveron="fills", hovertemplate=hover))
        shown.add(state)
        cx, cy = sum(p[0] for p in seat.points) / len(seat.points), sum(p[1] for p in seat.points) / len(seat.points)
        label = f"<b>{seat.name}</b>" + (f"<br>{len(rows)} item{'s' if len(rows) != 1 else ''}" if len(rows) else "")
        fig.add_annotation(x=cx, y=cy, text=label, showarrow=False, font=dict(color="#0f1f1d"))
    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(range=[1, 0], visible=False, scaleanchor="x", scaleratio=9 / 16)  # image y grows down
    return fig

page_header("Exam view", "Everything flagged during one session: a timeline, a summary per person and a "
            "printable report for the invigilator to sign.")
review_notice()

sessions = services.attendance.list_sessions()
if not sessions:
    empty_state("No sessions yet", "Create a session on the Attendance page, then run the camera during the exam.")
    st.stop()

ids = [s["id"] for s in sessions]
open_ids = [s["id"] for s in sessions if s["status"] == "open"]
by_id = {s["id"]: s for s in sessions}
sid = st.selectbox("Session", ids, index=ids.index(open_ids[0]) if open_ids else 0,
                   format_func=lambda i: session_label(by_id[i]), key="exam_session")

items = services.alerts.session_dataframe(sid)
records = items.to_dict("records")
for r in records:
    r["who"] = person_label(r, cfg.processing.show_names)
    r["observed"] = indicator_label(r["alert_type"])
    r["review"] = "Not yet reviewed" if r["status"] == "pending" else "Reviewed"
df = pd.DataFrame(records)

pending = int((items["status"] == "pending").sum())
hands = sum("hand_raised" in t.split("+") for t in items["alert_type"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Review items", len(items), border=True, icon=":material/flag:")
c2.metric("Not yet reviewed", pending, border=True, icon=":material/pending_actions:")
c3.metric("People flagged", df["who"].nunique() if not df.empty else 0, border=True, icon=":material/groups:")
c4.metric("Hands raised", hands, border=True, icon=":material/back_hand:",
          help="Usually a request for help. Raised hands never raise an item's priority.")

top_l, top_r = st.columns([3, 1], vertical_alignment="center")
top_l.caption("“Unidentified person (camera label N)” is a temporary label from the tracker. It can change if "
              "someone leaves the view and comes back, so it is never an identity.")
with top_r:
    go_button("Open review queue", "review", icon=":material/fact_check:", width="stretch")

tab_seats, tab_time, tab_people, tab_report = st.tabs([":material/event_seat: Seat map", ":material/timeline: Timeline",
                                                       ":material/groups: By person",
                                                       ":material/print: Report and sign-off"])

def seat_editor() -> None:
    """Admin tool: make a grid, add or remove single seats, preview, then save to exam.seats_file."""
    target = cfg.exam.seats_file
    if not target:
        st.caption("exam.seats_file is empty in settings.yaml, so the layout can only be edited there.")
        return
    if "seat_draft" not in st.session_state:
        st.session_state["seat_draft"] = list(cfg.exam.seats)
    draft: list[SeatConfig] = st.session_state["seat_draft"]

    grid_tab, add_tab, remove_tab = st.tabs(["Make a grid", "Add one seat", "Remove seats"])
    with grid_tab:
        g1, g2, g3 = st.columns(3)
        rows = g1.number_input("Rows", 1, 26, 3, key="sg_rows", help="Rows are named A, B, C... from the top")
        cols = g2.number_input("Seats per row", 1, 30, 4, key="sg_cols")
        gap = g3.slider("Space between seats", 0.0, 0.5, 0.1, 0.05, key="sg_gap")
        xr = st.slider("Left and right edges of the seating area", 0.0, 1.0, (0.05, 0.95), 0.01, key="sg_x")
        yr = st.slider("Top and bottom edges of the seating area", 0.0, 1.0, (0.25, 0.95), 0.01, key="sg_y")
        if st.button("Use this grid", icon=":material/grid_on:", key="sg_make"):
            try:
                st.session_state["seat_draft"] = grid_seats(int(rows), int(cols), (xr[0], yr[0], xr[1], yr[1]), gap)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with add_tab:
        a1, a2 = st.columns([1, 3])
        name = a1.text_input("Seat name", placeholder="e.g. D1", key="sa_name").strip()
        ax = a2.slider("Left and right edges", 0.0, 1.0, (0.40, 0.55), 0.01, key="sa_x")
        ay = a2.slider("Top and bottom edges", 0.0, 1.0, (0.40, 0.60), 0.01, key="sa_y")
        if st.button("Add seat", icon=":material/add:", key="sa_add"):
            try:
                if not name:
                    raise ValueError("Give the seat a name.")
                if any(s.name == name for s in draft):
                    raise ValueError(f"There is already a seat called {name}.")
                if ax[0] >= ax[1] or ay[0] >= ay[1]:
                    raise ValueError("The seat needs some width and height.")
                seat = SeatConfig(name=name, points=[(ax[0], ay[0]), (ax[1], ay[0]), (ax[1], ay[1]), (ax[0], ay[1])])
                st.session_state["seat_draft"] = [*draft, seat]
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with remove_tab:
        gone = st.multiselect("Seats to remove", [s.name for s in draft], key="sr_names")
        if st.button("Remove selected", icon=":material/delete:", key="sr_go", disabled=not gone):
            st.session_state["seat_draft"] = [s for s in draft if s.name not in gone]
            st.rerun()

    draft = st.session_state["seat_draft"]
    st.markdown(f"**Preview: {len(draft)} seat{'s' if len(draft) != 1 else ''}** (not saved yet)")
    if draft:
        st.plotly_chart(style_fig(seat_map(draft, items.iloc[0:0]), height=360), width="stretch",
                        key="seat_preview")
    changed = [s.model_dump() for s in draft] != [s.model_dump() for s in cfg.exam.seats]
    c1, c2 = st.columns([2, 1], vertical_alignment="center")
    sure = c1.checkbox(f"Replace the current {len(cfg.exam.seats)} seats with these {len(draft)}",
                       key="seat_confirm", disabled=not changed)
    if c2.button("Save seat layout", type="primary", icon=":material/save:", width="stretch",
                 disabled=not (changed and sure), key="seat_save"):
        try:
            write_seats_file(draft, target)
        except (ValueError, OSError) as exc:
            st.error(f"Could not save the layout: {exc}")
        else:
            services.audit.log(user["id"], "save_seat_layout", "exam_seats", None,
                               {"seats": len(draft), "names": [s.name for s in draft], "file": target})
            get_settings.cache_clear()          # the next page run and camera start read the new layout
            st.session_state.pop("seat_draft", None)
            st.session_state.pop("seat_confirm", None)
            st.toast("Seat layout saved. Restart the camera in Live view to use it.", icon=":material/check:")
            st.rerun()
    if st.button("Discard changes", key="seat_reset", type="tertiary", disabled=not changed):
        st.session_state.pop("seat_draft", None)
        st.rerun()


with tab_seats:
    if has_role(user, "admin"):
        with st.expander("Edit seat layout", icon=":material/edit:", expanded=not cfg.exam.seats):
            seat_editor()
    if not cfg.exam.seats:
        empty_state("No seats set up yet",
                    "An admin can make them above with 'Edit seat layout', or run "
                    "python scripts/make_seat_grid.py --rows 3 --cols 4 --save")
    else:
        st.plotly_chart(style_fig(seat_map(cfg.exam.seats, items), height=460), width="stretch")
        st.caption("Seats are drawn as the camera sees them (front of the image at the top). A seat shows "
                   "where items happened, not who was involved. Hover a seat for details.")
        unseated = int(items["seat"].isna().sum()) if not items.empty else 0
        if unseated:
            st.caption(f"{unseated} item{'s were' if unseated != 1 else ' was'} not in any seat "
                       "(for example someone standing in the aisle).")

with tab_time:
    if df.empty:
        empty_state("Nothing flagged in this session",
                    "Items appear here while the camera runs with this session selected.")
    else:
        people = sorted(df["who"].unique())
        fig = px.scatter(df, x="created_at", y="who", color="review", symbol="review",
                         color_discrete_map=STATUS_COLOUR, symbol_map=STATUS_SYMBOL,
                         category_orders={"who": people, "review": list(STATUS_COLOUR)},
                         custom_data=["id", "observed", "priority"],
                         labels={"created_at": "Time", "who": "", "review": "Review"})
        fig.update_traces(marker=dict(size=12, line=dict(width=2, color="rgba(255,255,255,.9)")),
                          hovertemplate="<b>%{customdata[1]}</b><br>Item #%{customdata[0]} · "
                                        "%{customdata[2]} priority<br>%{x|%H:%M:%S}<extra></extra>")
        st.plotly_chart(style_fig(fig, height=max(240, 60 + 46 * len(people))), width="stretch")

        counts: dict[str, int] = {}
        for t in df["alert_type"]:
            for k in t.split("+"):
                counts[k] = counts.get(k, 0) + 1
        bars = pd.DataFrame({"Observation": [indicator_label(k) for k in counts], "Items": list(counts.values())})
        bars = bars.sort_values("Items")
        fig2 = px.bar(bars, x="Items", y="Observation", orientation="h", text="Items",
                      color_discrete_sequence=["#0d7a6f"], labels={"Observation": ""})
        fig2.update_traces(textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x} item(s)<extra></extra>")
        fig2.update_xaxes(dtick=1)
        st.markdown("**What was observed**")
        st.plotly_chart(style_fig(fig2, height=max(200, 60 + 34 * len(bars))), width="stretch")

with tab_people:
    if df.empty:
        st.caption("No one has been flagged in this session.")
    else:
        rows = []
        for who, g in df.groupby("who"):
            kinds = sorted({k for t in g["alert_type"] for k in t.split("+")})
            seats = g["seat"].dropna()
            rows.append({"Person": who, "Seat": seats.mode().iat[0] if not seats.empty else "-", "Items": len(g), "Not yet reviewed": int((g["status"] == "pending").sum()),
                         "Highest priority": max(g["priority"], key=lambda p: PRIORITY_ORDER.get(p, 0)).capitalize(),
                         "Observed": ", ".join(indicator_label(k) for k in kinds),
                         "First": g["created_at"].min(), "Last": g["created_at"].max()})
        table = pd.DataFrame(rows).sort_values(["Not yet reviewed", "Items"], ascending=False)
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"First": st.column_config.DatetimeColumn(format="HH:mm"),
                                    "Last": st.column_config.DatetimeColumn(format="HH:mm")})
        st.caption("Sorted by items still to review. This is a to-do list for the invigilator, not a ranking.")

with tab_report:
    st.markdown("Download a printable record of every item in this session and the review decision for each. "
                "Open it in a browser and press **Ctrl+P → Save as PDF**. It contains no images.")
    if pending:
        st.warning(f"{pending} item{'s are' if pending != 1 else ' is'} not reviewed yet. Review them before "
                   "signing the report.", icon=":material/pending_actions:")
    try:
        report = services.reports.exam_report_html(sid, cfg.processing.show_names)
    except ValueError as exc:  # e.g. the session was deleted meanwhile
        st.error(str(exc))
    else:
        st.download_button("Download exam report", report.encode("utf-8"), f"exam_report_session_{sid}.html",
                           "text/html", type="primary", icon=":material/download:")
