"""Activity timeline: who was sitting, standing, walking... and when."""

from __future__ import annotations

from datetime import datetime, time, timedelta

import plotly.express as px
import streamlit as st

from shr.ui.common import (
    date_range_picker,
    empty_state,
    get_services,
    page_header,
    require_role,
    session_label,
    settings,
    show_table,
    style_fig,
)

user = require_role("viewer")
services = get_services()
cfg = settings()

page_header("Activity timeline", "Who was sitting, standing or walking, and when (estimated from body pose).")

COLOURS = {"sitting": "#0d7a6f", "standing": "#7fb7a8", "walking": "#3c6e91", "running": "#d1495b",
           "upstairs": "#f2a541", "downstairs": "#8c6bb1"}

with st.container(border=True):
    c1, c2 = st.columns([1.4, 1])
    with c1:
        start_day, end_day = date_range_picker("Dates", 1, key="activity")
    sessions = services.attendance.list_sessions()
    labels = {None: "All sessions"} | {s["id"]: session_label(s) for s in sessions}
    session_id = c2.selectbox("Session", list(labels), format_func=labels.get)

lo = datetime.combine(start_day, time.min)
hi = datetime.combine(end_day + timedelta(days=1), time.min)
df = services.activity.dataframe(lo, hi, session_id)

if df.empty:
    empty_state("No activity logged for this period",
                "Activity is logged from the Live view once an activity model is trained (scripts/train_activity.py).")
    st.stop()

if not cfg.processing.show_names:
    df["person"] = df.apply(lambda r: "Registered student" if r["student_id"] else r["person"], axis=1)

f1, f2 = st.columns([1.4, 1])
acts = f1.pills("Activities", sorted(df["activity"].unique()), selection_mode="multi", format_func=str.capitalize,
                key="act_pick")
people = f2.multiselect("People", sorted(df["person"].unique()), placeholder="Everyone", key="act_people")
min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05, key="act_conf")
if acts:
    df = df[df["activity"].isin(acts)]
if people:
    df = df[df["person"].isin(people)]
df = df[df["confidence"] >= min_conf]
if df.empty:
    st.info("No segments match these filters.", icon=":material/filter_alt_off:")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Segments", len(df), border=True, icon=":material/view_timeline:")
m2.metric("People", df["person"].nunique(), border=True, icon=":material/groups:")
m3.metric("Minutes logged", f"{df['seconds'].sum() / 60:.1f}", border=True, icon=":material/timer:")

with st.container(border=True):
    fig = px.timeline(df, x_start="started_at", x_end="ended_at", y="person", color="activity",
                      color_discrete_map=COLOURS, hover_data=["confidence", "track_id"])
    fig.update_yaxes(autorange="reversed", title=None)
    st.plotly_chart(style_fig(fig, height=max(300, 40 * df["person"].nunique() + 120)), width="stretch")

summary = df.groupby("activity")["seconds"].sum().div(60).round(1).reset_index(name="minutes")
left, right = st.columns([1, 2])
with left, st.container(border=True):
    st.markdown("#### Time per activity")
    donut = px.pie(summary, names="activity", values="minutes", hole=0.6, color="activity",
                   color_discrete_map=COLOURS)
    donut.update_traces(textinfo="percent", hovertemplate="%{label}: %{value} min<extra></extra>")
    st.plotly_chart(style_fig(donut, height=280), width="stretch")
with right, st.container(border=True):
    st.markdown("#### Segments")
    show_table(df.drop(columns=["id", "student_id"]), "", height=300, column_config={
        "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
        "seconds": st.column_config.NumberColumn("Seconds", format="%.0f")})
