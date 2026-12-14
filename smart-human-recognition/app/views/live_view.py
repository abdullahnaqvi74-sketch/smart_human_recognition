"""Live view: run the whole pipeline on the camera inside the dashboard.

Tip: for the smoothest video (and for demos) you can also run
    python scripts/run_live.py
which shows the same overlay in a desktop window.
"""

import time

import pandas as pd
import streamlit as st

from shr.camera import capture
from shr.camera.capture import Camera, CameraError
from shr.pipeline.factory import LiveSession
from shr.pipeline.overlay import draw_result
from shr.pipeline.pipeline import PipelineOptions
from shr.security.crypto import MissingKeyError
from shr.ui.common import get_services, page_header, require_role, session_label, settings

user = require_role("reviewer")
services = get_services()
cfg = settings()

page_header("Live view", "Run the camera: recognise enrolled students, record attendance and flag items for review.")

if cfg.demo_mode:
    # A cloud server has no webcam, and the demo must never take in real faces.
    st.info("This is the online demo, so the camera is off. The live view runs on the laptop next to the "
            "webcam: `python scripts/run_live.py` or this page in the local dashboard.",
            icon=":material/videocam_off:")
    st.stop()

sessions = services.attendance.open_sessions()
choices = [None] + [s["id"] for s in sessions]
labels = {None: "No attendance session (identify only)"} | {s["id"]: session_label(s) for s in sessions}
session_id = st.selectbox("Attendance session", choices, format_func=labels.get,
                          help="Open a session on the Attendance page first. Attendance is only recorded "
                               "while a session is selected here.")

# Activity needs a model trained on real recordings. Without one, keep the option off (no warning on start)
# rather than showing a module that cannot run.
activity_ready = cfg.model_path("activity_classifier").exists()

with st.expander("Modules and display", expanded=False, icon=":material/tune:"):
    c = st.columns(6)
    opt = PipelineOptions(
        face=c[0].checkbox("Faces", True), pose=c[1].checkbox("Pose", True),
        activity=c[2].checkbox("Activity", activity_ready, disabled=not activity_ready,
                               help=None if activity_ready else
                               "No activity model yet. Record clips with scripts/collect_activity_data.py, "
                               "then train with scripts/train_activity.py."),
        objects=c[3].checkbox("Objects", True), zones=c[4].checkbox("Zones", True), alerts=c[5].checkbox("Alerts", True))
    d = st.columns(3)
    show_skeleton = d[0].checkbox("Draw skeletons", True)
    show_zones = d[1].checkbox("Draw zones", True)
    source = d[2].text_input("Camera source", str(cfg.camera.source), key="live_source",
                             help="0 = built-in webcam, 1 = USB webcam, or a video file path")

    # ---- Find cameras: try numbers 0-4 and show a small preview of each working one
    camera_on = bool(st.session_state.get("live_run"))
    f1, f2 = st.columns([1, 3], vertical_alignment="center")
    if f1.button("Find cameras", icon=":material/search:", disabled=camera_on, key="find_cameras"):
        with st.spinner("Trying camera numbers 0 to 4, one at a time. This can take up to a minute..."):
            st.session_state["camera_probe"] = capture.probe_cameras(cfg.camera)
    f2.caption("Turn the camera off first." if camera_on else
               "Plug in an external webcam before searching. The previews are not saved.")
    probes = st.session_state.get("camera_probe")
    if probes:
        working = [p for p in probes if p.ok]
        if not working:
            st.warning("No working camera found. Close other apps that use the camera (Teams, Zoom, the "
                       "Camera app), check the cable, and allow camera access in Windows privacy settings.")
        cols = st.columns(max(len(working), 1))
        for col, p in zip(cols, working, strict=False):
            with col, st.container(border=True):
                st.image(p.frame, channels="BGR", width="stretch")
                chosen = st.session_state.get("live_source") == str(p.index)
                st.markdown(f"**Camera {p.index}** · {p.resolution[0]}×{p.resolution[1]}"
                            + ("  \n:green-badge[In use]" if chosen else ""))
                st.button(f"Use camera {p.index}", key=f"use_cam_{p.index}", disabled=chosen, width="stretch",
                          on_click=lambda i=p.index: st.session_state.update(live_source=str(i)))
        others = [f"{p.index}: {p.message.lower()}" for p in probes if not p.ok]
        st.caption("Not working - " + ", ".join(others) if others else "")
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.caption(f"This choice lasts until the dashboard restarts. To make it the default, set "
                   f"camera: source to the number in config/settings.yaml (now {cfg.camera.source}).")
        if c2.button("Clear results", key="clear_probe", type="tertiary"):
            st.session_state.pop("camera_probe", None)
            st.rerun()

run = st.toggle("Start camera", key="live_run")
stats_slot = st.empty()
frame_slot = st.empty()
status_slot = st.empty()
table_slot = st.empty()

if not run:
    with st.container(border=True):
        st.markdown("#### :material/videocam_off: Camera is off")
        st.markdown("Turn on **Start camera** to begin. Turning it off releases the camera.")
        st.markdown(
            ":green-badge[Attendance] " if session_id else ":gray-badge[Identify only - no session selected] ")
        enabled = [name for name, on in [("Faces", opt.face), ("Pose", opt.pose), ("Activity", opt.activity),
                                         ("Objects", opt.objects), ("Zones", opt.zones), ("Alerts", opt.alerts)]
                   if on]
        st.caption("Modules on: " + (", ".join(enabled) if enabled else "none"))
        if not activity_ready:
            st.caption(":material/info: Activity recognition is not set up yet (no trained model), so it is "
                       "switched off. Attendance, phone, head-direction and zone indicators all work.")
    st.stop()

try:
    live = LiveSession(cfg, services, opt, session_id=session_id)
except MissingKeyError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # show the reason instead of a stack trace
    st.error(f"Could not start the pipeline: {exc}")
    st.stop()

for w in live.warnings:
    st.warning(w)

camera = Camera(cfg.camera, source=source)
try:
    camera.open()
    last_table = 0.0
    while True:
        frame = camera.read()
        if frame is None:
            st.warning("The camera or video stopped sending frames.")
            break
        result = live.process(frame)
        frame_slot.image(draw_result(frame, result, cfg, show_skeleton, show_zones), channels="BGR")
        if time.time() - last_table > 1.0:
            last_table = time.time()
            timings = "  ".join(f"{k} {v:.0f} ms" for k, v in result.timings.items())
            status_slot.caption(f"Processing time per frame: {timings}")
            with stats_slot.container():
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("FPS", f"{result.fps:.1f}", border=True, icon=":material/speed:")
                s2.metric("People in view", len(result.tracks), border=True, icon=":material/groups:")
                s3.metric("Recognised", sum(1 for t in result.tracks if t.identity.status == "matched"),
                          border=True, icon=":material/how_to_reg:")
                s4.metric("Saved events", live.writer.written, border=True, icon=":material/save:")
            show_names = cfg.processing.show_names
            rows = [{
                "track": t.track_id,
                # same rule as the video overlay: names only when processing.show_names is on
                "identity": ((t.student_name if show_names and t.student_name else "Registered student")
                             if t.identity.status == "matched" else t.identity.status),
                "face score": round(t.identity.score, 2) if t.identity.face_checked else None,
                "activity": t.activity or "-",
                "head": t.head.label if t.head else "-",
                "object": t.watched_object.class_name if t.watched_object else "-",
                "zone": t.restricted_zone or "-",
            } for t in result.tracks]
            table_slot.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
                "face score": st.column_config.ProgressColumn("Face score", min_value=0.0, max_value=1.0,
                                                              format="%.2f")})
except CameraError as exc:
    st.error(str(exc))
finally:
    camera.release()
    live.close()
