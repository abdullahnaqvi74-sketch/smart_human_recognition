"""Face enrolment (Phase 4). Admin only.

Face photos are checked for quality, turned into templates and then thrown
away. Only the encrypted template (128 numbers) is stored.
"""

import hashlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from shr.face.detector import FaceDetector
from shr.face.embedder import FaceEmbedder
from shr.face.gallery import FaceGallery
from shr.face.quality import check_face_quality
from shr.security.crypto import MissingKeyError
from shr.ui.common import get_services, page_header, require_role, settings, step_bar

user = require_role("admin")
services = get_services()
cfg = settings()
fs = cfg.face


@st.cache_resource(show_spinner="Loading face models...")
def load_face_models(det_path: str, rec_path: str, score: float):
    return FaceDetector(det_path, score), FaceEmbedder(rec_path)


page_header("Face enrolment", "Only enrol people who have given informed consent. Photos are not stored: "
            "only an encrypted face template is kept, and it can be deleted at any time.")

try:
    services.cipher()
    detector, embedder = load_face_models(str(cfg.model_path("face_detector")), str(cfg.model_path("face_recognizer")),
                                          fs.detect_score_threshold)
except (MissingKeyError, FileNotFoundError) as exc:
    st.error(str(exc))
    st.stop()

state = st.session_state.setdefault("enrol", {"student_id": None, "pending": [], "seen": set(), "msg": None})


def reset_photos(student_id=None) -> None:
    state.update(student_id=student_id, pending=[], seen=set())


def process_image(data: bytes, student_id: int) -> tuple[bool, str]:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False, "Could not read that image."
    report = check_face_quality(img, detector.detect(img), fs.enrollment_min_face_size, fs.enrollment_min_sharpness)
    if not report.ok:
        return False, "Photo rejected: " + " ".join(report.reasons)
    emb = embedder.embed(img, report.face)
    notes = []
    # Same person as the other photos?
    if state["pending"]:
        sims = [float(np.dot(emb, p["emb"])) for p in state["pending"]]
        if min(sims) < fs.review_threshold:
            notes.append("This photo looks less similar to the others - check it is the same person.")
    # Already enrolled as somebody else?
    others = [(sid, n, e) for sid, n, e in services.students.gallery_templates() if sid != student_id]
    if others:
        gallery = FaceGallery(fs.match_threshold, fs.review_threshold)
        gallery.load(others)
        m = gallery.match(emb)
        if m.status == "match":
            notes.append(f"Warning: this face also matches {gallery.names[m.student_id]} (score {m.score:.2f}).")
    thumb = cv2.cvtColor(embedder.align(img, report.face), cv2.COLOR_BGR2RGB)
    state["pending"].append({"emb": emb, "quality": report.sharpness, "thumb": thumb})
    return True, f"Photo accepted (sharpness {report.sharpness:.0f}). " + " ".join(notes)


tab_enrol, tab_list = st.tabs([":material/person_add: Enrol a student", ":material/groups: Enrolled students"])

with tab_enrol:
    n_photos = len(state["pending"])
    step = 0 if state["student_id"] is None else (1 if n_photos < fs.enrollment_min_images else 2)
    step_bar(step + 1, 3)
    st.caption(["Step 1 of 3 · choose or create the student",
                "Step 2 of 3 · add face photos",
                "Step 3 of 3 · save the encrypted templates"][step])
    st.markdown("#### :material/badge: Step 1 - Student and consent")
    mode = st.radio("Student", ["New student", "Existing student"], horizontal=True)
    if mode == "New student":
        with st.form("new_student", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            code = c1.text_input("Student code")
            name = c2.text_input("Full name")
            group = c3.text_input("Group / class (optional)")
            consent = st.checkbox(
                f"I confirm this person has read the information sheet and signed consent form version "
                f"{cfg.privacy.consent_version} for their face to be processed for attendance.")
            if st.form_submit_button("Create student", type="primary"):
                try:
                    sid = services.students.create(code, name, group, consent_given=consent,
                                                   consent_version=cfg.privacy.consent_version, actor_id=user["id"])
                    reset_photos(sid)
                    state["msg"] = f"Created {name}. Now add face photos."
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    else:
        students = services.students.list()
        if students:
            options = {s["id"]: f"{s['full_name']} ({s['student_code']}) - {s['templates']} templates" for s in students}
            current = state["student_id"] if state["student_id"] in options else None
            sid = st.selectbox("Choose student", list(options), format_func=options.get,
                               index=list(options).index(current) if current else 0)
            if sid != state["student_id"]:
                reset_photos(sid)
        else:
            st.caption("No students yet. Create one first.")

    student_id = state["student_id"]
    if student_id is not None:
        student = next((s for s in services.students.list() if s["id"] == student_id), None)
        st.markdown(f"#### :material/photo_camera: Step 2 - Face photos for "
                    f"{student['full_name'] if student else 'student'}")
        st.caption(f"Add at least {fs.enrollment_min_images} photos: looking straight, slightly left and slightly "
                   "right, with good light in front of the face and nobody else in view.")
        if state["msg"]:
            st.success(state["msg"])
            state["msg"] = None
        source = None if cfg.demo_mode else st.radio("Photo source", ["Camera", "Upload files"],
                                                      horizontal=True)
        if source is None:
            # The cloud demo holds fictional people only: no face photos and no templates ever go in.
            st.info("This is the online demo, so adding face photos is turned off and no face data is "
                    "stored here. Enrol real students in the local dashboard on the laptop.",
                    icon=":material/no_photography:")
        elif source == "Camera":
            shot = st.camera_input("Take a photo", key=f"cam_{student_id}_{len(state['pending'])}")
            if shot is not None:
                digest = hashlib.sha1(shot.getvalue()).hexdigest()
                if digest not in state["seen"]:
                    state["seen"].add(digest)
                    ok, msg = process_image(shot.getvalue(), student_id)
                    if ok:
                        state["msg"] = msg
                        st.rerun()  # fresh camera widget for the next photo
                    st.warning(msg)
        else:
            files = st.file_uploader("Upload photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                                     key=f"upload_{student_id}")
            for f in files or []:
                data = f.getvalue()
                digest = hashlib.sha1(data).hexdigest()
                if digest in state["seen"]:
                    continue
                state["seen"].add(digest)
                ok, msg = process_image(data, student_id)
                (st.success if ok else st.warning)(f"{f.name}: {msg}")

        pending = state["pending"]
        need = fs.enrollment_min_images
        st.progress(min(len(pending) / need, 1.0),
                    text=f"{len(pending)} of {need} photos" + (" · ready to save" if len(pending) >= need else ""))
        if pending:
            cols = st.columns(min(len(pending), 6))
            for i, p in enumerate(pending):
                cols[i % len(cols)].image(p["thumb"], caption=f"#{i + 1} · sharpness {p['quality']:.0f}", width=96)
        c1, c2 = st.columns(2)
        if c1.button(f"Save {len(pending)} templates", type="primary", icon=":material/lock:",
                     disabled=len(pending) < fs.enrollment_min_images):
            n = services.students.add_templates(student_id, [p["emb"] for p in pending], embedder.model_name,
                                                [p["quality"] for p in pending], user["id"])
            reset_photos(student_id)
            state["msg"] = f"Saved {n} encrypted templates."
            st.rerun()
        if c2.button("Clear photos", disabled=not pending):
            reset_photos(student_id)
            st.rerun()

with tab_list:
    students = services.students.list(include_inactive=True)
    df = pd.DataFrame(students)
    if not df.empty:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Students", len(df), border=True, icon=":material/groups:")
        m2.metric("Active", int(df["active"].sum()), border=True, icon=":material/check_circle:")
        m3.metric("With templates", int((df["templates"] > 0).sum()), border=True, icon=":material/face:")
        m4.metric("Need photos", int((df["templates"] == 0).sum()), border=True, icon=":material/add_a_photo:")
        f1, f2, f3 = st.columns([1.4, 1, 1])
        query = f1.text_input("Search", placeholder="Name or code", key="enrol_search").strip().lower()
        groups = sorted(g for g in df["group"].dropna().unique() if g)
        group = f2.selectbox("Group", ["All", *groups], key="enrol_group")
        which = f3.segmented_control("Show", ["All", "Active", "No templates"], default="All",
                                     key="enrol_show") or "All"
        df = df[["student_code", "full_name", "group", "templates", "consent_version", "consent_recorded_at", "active"]]
        if query:
            df = df[(df["full_name"] + " " + df["student_code"]).str.lower().str.contains(query, regex=False)]
        if group != "All":
            df = df[df["group"] == group]
        if which == "Active":
            df = df[df["active"].astype(bool)]
        elif which == "No templates":
            df = df[df["templates"] == 0]
        st.dataframe(df, hide_index=True, column_config={
            "student_code": "Code", "full_name": "Name", "group": "Group",
            "templates": st.column_config.ProgressColumn(
                "Templates", min_value=0,
                max_value=max([fs.enrollment_min_images] + [s["templates"] for s in students]), format="%d"),
            "consent_version": "Consent form", "consent_recorded_at": st.column_config.DatetimeColumn(
                "Consent recorded", format="D MMM YYYY"),
            "active": st.column_config.CheckboxColumn("Active")})
    else:
        st.caption("No students enrolled yet.")
    if students:
        st.markdown("#### :material/manage_accounts: Manage a student")
        options = {s["id"]: f"{s['full_name']} ({s['student_code']})" for s in students}
        sid = st.selectbox("Student", list(options), format_func=options.get, key="manage_student")
        chosen = next(s for s in students if s["id"] == sid)

        with st.expander("Edit details", icon=":material/edit:"):
            with st.form(f"edit_student_{sid}"):
                e1, e2, e3 = st.columns(3)
                new_code = e1.text_input("Student code", chosen["student_code"], key=f"edit_code_{sid}")
                new_name = e2.text_input("Full name", chosen["full_name"], key=f"edit_name_{sid}")
                new_group = e3.text_input("Group / class (optional)", chosen["group"] or "", key=f"edit_group_{sid}",
                                          help="Session rosters use this group.")
                recorded = chosen["consent_recorded_at"]
                st.caption(f"Consent: form version {chosen['consent_version']}"
                           + (f", recorded {recorded:%d %b %Y}" if recorded else "")
                           + ". Consent cannot be edited here, because it records what the student signed.")
                if st.form_submit_button("Save changes", type="primary", icon=":material/save:"):
                    try:
                        changed = services.students.update_details(sid, student_code=new_code, full_name=new_name,
                                                                   group_name=new_group, actor_id=user["id"])
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        if changed:
                            st.toast("Saved: " + ", ".join(c.replace("_", " ") for c in changed) + ".",
                                     icon=":material/check:")
                            st.rerun()
                        st.info("Nothing changed.")
            st.caption("If the camera is running, restart it to show a changed name on the video.")
        confirm = st.checkbox("I understand this permanently deletes this student's face templates "
                              "(attendance history is kept).", key=f"confirm_delete_{sid}")
        c1, c2 = st.columns(2)
        if c1.button("Delete biometric data", disabled=not confirm):
            n = services.students.delete_templates(sid, user["id"])
            st.success(f"Deleted {n} templates.")
        if chosen["active"]:
            confirm_deactivate = c2.checkbox("Stop recognising this student and leave them off new rosters.",
                                             key=f"confirm_deactivate_{sid}")
            toggle_clicked = c2.button("Deactivate student", disabled=not confirm_deactivate)
        else:
            toggle_clicked = c2.button("Reactivate student")
        if toggle_clicked:
            services.students.set_active(sid, not chosen["active"], user["id"])
            st.rerun()

        with st.expander("Delete this student completely", icon=":material/person_remove:"):
            st.markdown("Use this when consent is withdrawn or the student was added by mistake. "
                        "To keep their attendance history, use **Deactivate** instead.")
            counts = services.students.erasure_preview(sid)
            st.markdown(
                f"- **Deleted:** the student record, {counts['face_templates']} face template(s) and "
                f"{counts['attendance_records']} attendance record(s)\n"
                f"- **Kept but made anonymous:** {counts['review_items']} review item(s), "
                f"{counts['activity_segments']} activity segment(s) and {counts['zone_events']} zone event(s)\n"
                "- **Kept in the audit log:** that a student was deleted, by you, when and why "
                "(not their name or code)")
            reason = st.text_input("Reason", key=f"erase_reason_{sid}",
                                   placeholder="e.g. Consent withdrawn on 14 Dec")
            typed = st.text_input(f"Type the student code **{chosen['student_code']}** to confirm",
                                  key=f"erase_code_{sid}")
            sure = st.checkbox("I understand this cannot be undone.", key=f"erase_sure_{sid}")
            ready = sure and bool(reason.strip()) and typed.strip() == chosen["student_code"]
            if st.button("Delete student permanently", type="primary", icon=":material/delete_forever:",
                         disabled=not ready, key=f"erase_go_{sid}"):
                try:
                    done = services.students.delete_student(sid, reason, typed, user["id"])
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    for k in (f"erase_reason_{sid}", f"erase_code_{sid}", f"erase_sure_{sid}", "manage_student"):
                        st.session_state.pop(k, None)
                    if state.get("student_id") == sid:
                        reset_photos(None)
                    st.toast(f"Student deleted ({done['face_templates']} templates, "
                             f"{done['attendance_records']} attendance records).", icon=":material/delete_forever:")
                    st.rerun()
            st.caption("If the camera is running, restart it afterwards so it forgets this face.")
