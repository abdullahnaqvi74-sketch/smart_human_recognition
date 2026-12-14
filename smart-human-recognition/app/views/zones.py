"""Zone history, plus a preview to check where your zones are on the camera image."""

from __future__ import annotations

from datetime import datetime, time, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from shr.camera.capture import Camera, CameraError
from shr.pipeline.overlay import draw_seats, draw_zones
from shr.ui.common import (
    date_range_picker,
    empty_state,
    get_services,
    has_role,
    page_header,
    require_role,
    settings,
    show_table,
    style_fig,
)

user = require_role("viewer")
services = get_services()
cfg = settings()

page_header("Zone history", "Entry and exit lines, restricted areas, and every crossing logged by the camera.")

left, right = st.columns([1.6, 1])
with left, st.container(border=True):
    st.markdown("#### Configured zones")
    if cfg.zones:
        show_table(pd.DataFrame([{"name": z.name, "type": z.type, "restricted": z.restricted,
                                  "points": str(z.points)} for z in cfg.zones]), "",
                   column_config={"restricted": st.column_config.CheckboxColumn("Restricted")})
    else:
        st.caption("No zones configured.")
    st.caption("Zones are set in config/settings.yaml as fractions of the frame (0 to 1). "
               "Restart the dashboard after editing.")
with right, st.container(border=True):
    st.markdown("#### Check the zones on camera")
    st.caption("Takes one picture and draws the zones and exam seats on it. The picture is not saved, and "
               "it disappears when you sign out or press Clear.")
    if cfg.demo_mode:
        st.info("The online demo has no camera. Use the local dashboard on the laptop for this check.",
                icon=":material/videocam_off:")
    elif has_role(user, "reviewer"):
        b1, b2 = st.columns([3, 1])
        if b1.button("Preview zones on the camera", icon=":material/photo_camera:", width="stretch"):
            st.session_state.pop("zone_preview", None)
            try:
                with st.spinner("Starting the camera..."), Camera(cfg.camera) as cam:
                    frame = None
                    for _ in range(10):  # let the camera adjust its exposure; keep the last good picture
                        f = cam.read()
                        if f is not None:
                            frame = f
                if frame is None:
                    st.error("The camera opened but sent no picture. Try again, or try another camera "
                             "number in config/settings.yaml (camera: source).")
                else:
                    draw_zones(frame, cfg.zones)
                    draw_seats(frame, cfg.exam.seats)
                    st.session_state["zone_preview"] = frame
            except CameraError as exc:
                st.error(str(exc))
        if b2.button("Clear", width="stretch", disabled="zone_preview" not in st.session_state):
            st.session_state.pop("zone_preview", None)
            st.rerun()
        if "zone_preview" in st.session_state:
            st.image(st.session_state["zone_preview"], channels="BGR", width="stretch")
        st.caption("If the camera is running in Live view, turn it off there first: only one page can use it.")
    else:
        st.caption("Reviewers and administrators can preview the camera.")

st.markdown("#### Events")
with st.container(border=True):
    start_day, end_day = date_range_picker("Dates", 7, key="zones")
df = services.zones.dataframe(datetime.combine(start_day, time.min),
                              datetime.combine(end_day + timedelta(days=1), time.min))
if df.empty:
    empty_state("No zone events in this period", "Crossings are logged while the Live view is running.")
    st.stop()

if not cfg.processing.show_names:
    df["person"] = df["person"].where(df["person"].str.startswith("person #"), "Registered student")

f1, f2 = st.columns(2)
zone_pick = f1.pills("Zones", sorted(df["zone"].unique()), selection_mode="multi", key="zone_pick")
event_pick = f2.pills("Events", sorted(df["event"].unique()), selection_mode="multi",
                      format_func=lambda e: e.replace("_", " ").capitalize(), key="zone_event")
if zone_pick:
    df = df[df["zone"].isin(zone_pick)]
if event_pick:
    df = df[df["event"].isin(event_pick)]
if df.empty:
    st.info("No events match these filters.", icon=":material/filter_alt_off:")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Events", len(df), border=True, icon=":material/swap_horiz:")
m2.metric("Entries", int((df["event"] == "entry").sum()), border=True, icon=":material/login:")
m3.metric("Exits", int((df["event"] == "exit").sum()), border=True, icon=":material/logout:")

palette = ["#0d7a6f", "#f2a541", "#3c6e91", "#d1495b"]
c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("#### By zone")
    counts = df.groupby(["zone", "event"]).size().reset_index(name="count")
    fig = px.bar(counts, x="zone", y="count", color="event", barmode="group", color_discrete_sequence=palette)
    fig.update_layout(xaxis_title=None, yaxis_title="Events")
    st.plotly_chart(style_fig(fig, height=300), width="stretch")
with c2, st.container(border=True):
    st.markdown("#### By hour of day")
    hourly = df.assign(hour=pd.to_datetime(df["created_at"]).dt.hour).groupby(["hour", "event"]).size()
    hourly = hourly.reset_index(name="count")
    fig = px.bar(hourly, x="hour", y="count", color="event", color_discrete_sequence=palette)
    fig.update_layout(xaxis_title="Hour", yaxis_title="Events", bargap=0.2)
    fig.update_xaxes(dtick=1)
    st.plotly_chart(style_fig(fig, height=300), width="stretch")
show_table(df.drop(columns=["id"]), "", column_config={
    "created_at": st.column_config.DatetimeColumn("Time", format="D MMM, HH:mm:ss")})
