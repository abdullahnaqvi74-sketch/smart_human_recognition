"""Smoke tests: every dashboard page renders without an exception (camera left off)."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

APP = Path(__file__).resolve().parents[1] / "app"
PAGES = ["overview", "live_view", "review_queue", "exam", "attendance", "activity", "zones", "reports", "enrollment", "admin"]


@pytest.fixture
def fresh_app(settings, services, admin_id):
    import streamlit as st

    from shr.config import get_settings

    get_settings.cache_clear()
    st.cache_resource.clear()
    yield {"id": admin_id, "username": "admin", "role": "admin"}
    get_settings.cache_clear()
    st.cache_resource.clear()


def test_login_page_renders(fresh_app):
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Sign in" in b.label for b in at.button) or at.text_input


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(fresh_app, page):
    at = AppTest.from_file(str(APP / "views" / f"{page}.py"), default_timeout=30)
    at.session_state["user"] = fresh_app
    at.run()
    assert not at.exception, at.exception


def test_viewer_cannot_open_admin(fresh_app):
    at = AppTest.from_file(str(APP / "views" / "admin.py"), default_timeout=30)
    at.session_state["user"] = {**fresh_app, "role": "viewer"}
    at.run()
    assert not at.exception
    assert any("admin" in e.value for e in at.error)


@pytest.fixture
def populated(fresh_app, services):
    from datetime import datetime, timedelta

    import numpy as np

    admin = fresh_app["id"]
    ada = services.students.create("S1", "Ada Lovelace", "G1", consent_given=True, consent_version="1.0")
    alan = services.students.create("S2", "Alan Turing", "G1", consent_given=True, consent_version="1.0")
    services.students.add_templates(ada, [np.ones(128, np.float32) / np.sqrt(128)] * 3, "sface_2021dec")
    start = datetime.now() - timedelta(minutes=20)
    sid = services.attendance.create_session("ML Week 5", start, start + timedelta(hours=2), "B12", "G1")
    services.attendance.open_session(sid, admin)
    services.attendance.mark_observed(ada, sid, start + timedelta(minutes=1), 0.71)
    services.alerts.create(alert_type="face_needs_review", priority="low", reasons=["score 0.40"], session_id=sid,
                           candidate_student_id=alan, score=0.4, track_id=3)
    services.alerts.create(alert_type="object_visible+head_down", priority="medium",
                           reasons=["cell phone visible for 6 s", "Looking down for 16 s"], session_id=sid, track_id=4)
    now = datetime.now()
    for i, act in enumerate(["sitting", "standing", "walking"]):
        services.activity.log_segment(track_id=1, activity=act, confidence=0.8, session_id=sid, student_id=ada,
                                      started_at=now - timedelta(minutes=10 - i * 3),
                                      ended_at=now - timedelta(minutes=8 - i * 3))
    services.zones.log(zone_name="Main door", event_type="entry", track_id=1, session_id=sid, student_id=ada)
    return fresh_app


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_data(populated, page):
    at = AppTest.from_file(str(APP / "views" / f"{page}.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    assert not at.exception, at.exception


def test_demo_mode_turns_off_live_camera(fresh_app, monkeypatch):
    monkeypatch.setenv("SHR_DEMO_MODE", "1")
    at = AppTest.from_file(str(APP / "views" / "live_view.py"), default_timeout=30)
    at.session_state["user"] = fresh_app
    at.run()
    assert not at.exception
    assert any("camera is off" in i.value for i in at.info)
    assert not at.button  # no start button, no Find cameras


def test_demo_mode_turns_off_face_photos(populated, services, monkeypatch):
    monkeypatch.setenv("SHR_DEMO_MODE", "1")
    at = AppTest.from_file(str(APP / "views" / "enrollment.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    at.radio[0].set_value("Existing student").run()
    assert not at.exception
    assert any("adding face photos is turned off" in i.value for i in at.info)
    assert not any(r.label == "Photo source" for r in at.radio)


@pytest.mark.parametrize("page", ["overview", "reports"])
def test_pages_listing_review_items_show_notice(populated, page):
    at = AppTest.from_file(str(APP / "views" / f"{page}.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    assert not at.exception
    assert any("prompts to look, not evidence" in i.value for i in at.info)


def test_admin_deactivate_needs_confirmation(fresh_app):
    at = AppTest.from_file(str(APP / "views" / "admin.py"), default_timeout=30)
    at.session_state["user"] = fresh_app
    at.run()
    assert not at.exception
    deactivate = next(b for b in at.button if b.label == "Deactivate")
    assert deactivate.disabled
    assert next(b for b in at.button if b.label == "Save role").disabled   # role unchanged


def test_indicator_label_describes_each_observation():
    from shr.ui.common import indicator_label

    assert indicator_label("object_visible+head_down") == "Phone visible + Looking down"
    assert indicator_label("something_new") == "Something new"


def test_review_queue_priority_filter_hides_other_items(populated):
    at = AppTest.from_file(str(APP / "views" / "review_queue.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    assert any(b.label.startswith("Dismiss (nothing") for b in at.button)
    at.session_state["rq_prio"] = ["high"]
    at.run()
    assert not at.exception
    assert not any(b.label.startswith("Dismiss") for b in at.button)


def test_review_queue_dismiss_button(populated):
    at = AppTest.from_file(str(APP / "views" / "review_queue.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    dismiss = [b for b in at.button if b.label.startswith("Dismiss (nothing")]
    assert dismiss
    dismiss[0].click().run()
    assert not at.exception


def test_exam_view_shows_notice_and_report(populated):
    at = AppTest.from_file(str(APP / "views" / "exam.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    assert not at.exception
    assert any("prompts to look, not evidence" in i.value for i in at.info)
    assert any("not reviewed yet" in w.value for w in at.warning)      # the fixture has pending items


def test_viewer_cannot_open_exam_view(fresh_app):
    at = AppTest.from_file(str(APP / "views" / "exam.py"), default_timeout=30)
    at.session_state["user"] = {**fresh_app, "role": "viewer"}
    at.run()
    assert not at.exception
    assert any("reviewer" in e.value for e in at.error)


def test_exam_seat_map_with_seats(populated, services):
    from shr.config import get_settings
    from shr.zones.seats import grid_seats

    sid = services.attendance.list_sessions()[0]["id"]
    services.alerts.create(alert_type="seat_empty", priority="low", reasons=["Seat A1 empty for 3 min"],
                           session_id=sid, seat="A1")
    get_settings().exam.seats = grid_seats(2, 2)        # the page reads the same cached settings object
    at = AppTest.from_file(str(APP / "views" / "exam.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    assert not at.exception
    assert not any("No seats set up yet" in m.value for m in at.markdown)


def test_admin_saves_seat_layout_from_exam_view(populated, services, tmp_path):
    from shr.config import get_settings, read_seats_file

    target = tmp_path / "seats.yaml"
    cfg = get_settings()
    cfg.exam.seats, cfg.exam.seats_file = [], str(target)    # never touch the real config/seats.yaml
    at = AppTest.from_file(str(APP / "views" / "exam.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.run()
    assert not at.exception
    at.number_input(key="sg_rows").set_value(2)
    at.number_input(key="sg_cols").set_value(5)
    at.button(key="sg_make").click().run()
    assert not at.exception
    assert at.button(key="seat_save").disabled                 # needs the confirmation tick first
    at.checkbox(key="seat_confirm").check().run()
    at.button(key="seat_save").click().run()
    assert not at.exception
    assert [s.name for s in read_seats_file(target)][:3] == ["A1", "A2", "A3"]
    assert len(read_seats_file(target)) == 10
    assert "save_seat_layout" in set(services.audit.dataframe()["action"])


def test_reviewer_cannot_edit_seats(populated):
    at = AppTest.from_file(str(APP / "views" / "exam.py"), default_timeout=30)
    at.session_state["user"] = {**populated, "role": "reviewer"}
    at.run()
    assert not at.exception
    assert not any(b.key == "seat_save" for b in at.button)


def test_admin_deletes_dismissed_test_items(populated, services):
    admin = populated["id"]
    for a in services.alerts.list(status="pending"):
        services.alerts.dismiss(a["id"], admin, "camera test")
    at = AppTest.from_file(str(APP / "views" / "review_queue.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.session_state["rq_status"] = "dismissed"
    at.run()
    assert not at.exception
    assert at.button(key="del_go").disabled                          # nothing chosen, no reason, no tick
    at.button(key="del_all").click().run()
    at.text_input(key="del_reason").input("Test data from camera setup").run()
    at.checkbox(key="del_confirm").check().run()
    at.button(key="del_go").click().run()
    assert not at.exception
    assert services.alerts.list(status="dismissed") == []
    assert "delete_test_review_items" in set(services.audit.dataframe()["action"])


def test_reviewer_cannot_delete_items(populated, services):
    for a in services.alerts.list(status="pending"):
        services.alerts.dismiss(a["id"], populated["id"], "camera test")
    at = AppTest.from_file(str(APP / "views" / "review_queue.py"), default_timeout=30)
    at.session_state["user"] = {**populated, "role": "reviewer"}
    at.session_state["rq_status"] = "dismissed"
    at.run()
    assert not at.exception
    assert not any(b.key == "del_go" for b in at.button)


def test_admin_deletes_student_from_enrolment_page(populated, services):
    ada = next(s for s in services.students.list() if s["student_code"] == "S1")
    at = AppTest.from_file(str(APP / "views" / "enrollment.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.session_state["manage_student"] = ada["id"]
    at.run()
    assert not at.exception
    go = f"erase_go_{ada['id']}"
    assert at.button(key=go).disabled                                   # reason, code and tick needed
    at.text_input(key=f"erase_reason_{ada['id']}").input("Added by mistake").run()
    at.text_input(key=f"erase_code_{ada['id']}").input("S1").run()
    at.checkbox(key=f"erase_sure_{ada['id']}").check().run()
    assert not at.button(key=go).disabled
    at.button(key=go).click().run()
    assert not at.exception
    assert "S1" not in {s["student_code"] for s in services.students.list(include_inactive=True)}


def test_admin_edits_student_details(populated, services):
    ada = next(s for s in services.students.list() if s["student_code"] == "S1")
    at = AppTest.from_file(str(APP / "views" / "enrollment.py"), default_timeout=30)
    at.session_state["user"] = populated
    at.session_state["manage_student"] = ada["id"]
    at.run()
    assert not at.exception
    at.text_input(key=f"edit_name_{ada['id']}").input("Ada King")
    at.text_input(key=f"edit_group_{ada['id']}").input("G2")
    next(b for b in at.button if b.label == "Save changes").click().run()
    assert not at.exception
    row = next(s for s in services.students.list() if s["id"] == ada["id"])
    assert row["full_name"] == "Ada King" and row["group"] == "G2" and row["student_code"] == "S1"


def test_live_view_find_cameras_and_choose_one(fresh_app, monkeypatch):
    import numpy as np

    from shr.camera import capture

    fake = [capture.CameraProbe(0, True, (1280, 720), np.zeros((18, 32, 3), np.uint8), "Working"),
            capture.CameraProbe(1, True, (640, 480), np.zeros((24, 32, 3), np.uint8), "Working"),
            capture.CameraProbe(2, False, message="No camera")]
    monkeypatch.setattr(capture, "probe_cameras", lambda *a, **k: fake)
    at = AppTest.from_file(str(APP / "views" / "live_view.py"), default_timeout=30)
    at.session_state["user"] = fresh_app
    at.run()
    at.button(key="find_cameras").click().run()
    assert not at.exception
    assert any(b.key == "use_cam_1" for b in at.button)
    at.button(key="use_cam_1").click().run()
    assert not at.exception
    assert at.text_input(key="live_source").value == "1"
    assert at.button(key="use_cam_1").disabled                  # already chosen
