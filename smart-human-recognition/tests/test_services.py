from datetime import date, datetime, timedelta

import numpy as np
import pytest

from shr.security.crypto import TemplateCipher, generate_key
from shr.security.passwords import hash_password, verify_password


def test_password_hashing():
    h = hash_password("correct horse")
    assert verify_password("correct horse", h)
    assert not verify_password("wrong", h)
    assert not verify_password("x", "garbage")


def test_template_encryption_roundtrip():
    c = TemplateCipher(generate_key())
    v = np.random.default_rng(0).normal(size=128).astype(np.float32)
    token = c.encrypt(v)
    assert v.tobytes() not in token
    assert np.allclose(c.decrypt(token), v)
    with pytest.raises(ValueError):
        TemplateCipher(generate_key()).decrypt(token)


def test_users_and_last_admin_protection(services, admin_id):
    assert services.users.authenticate("admin", "password123")["role"] == "admin"
    assert services.users.authenticate("admin", "nope") is None
    with pytest.raises(ValueError):
        services.users.create("admin", "password123")
    with pytest.raises(ValueError):
        services.users.create("bob", "short")
    with pytest.raises(ValueError):
        services.users.set_role(admin_id, "viewer", admin_id)
    with pytest.raises(ValueError):
        services.users.set_active(admin_id, False, admin_id)


def test_student_requires_consent_and_templates_are_encrypted(services, admin_id):
    with pytest.raises(ValueError):
        services.students.create("S1", "No Consent", consent_given=False, consent_version="1.0")
    sid = services.students.create("S1", "Ada", "G1", consent_given=True, consent_version="1.0", actor_id=admin_id)
    emb = np.ones(128, np.float32) / np.sqrt(128)
    services.students.add_templates(sid, [emb, emb, emb], "sface_2021dec", [100, 90, 80], admin_id)
    gallery = services.students.gallery_templates()
    assert len(gallery) == 3 and gallery[0][1] == "Ada" and np.allclose(gallery[0][2], emb)
    assert services.students.delete_templates(sid, admin_id) == 3
    assert services.students.gallery_templates() == []


def test_attendance_flow(services, admin_id):
    ada = services.students.create("S1", "Ada", "G1", consent_given=True, consent_version="1.0")
    alan = services.students.create("S2", "Alan", "G1", consent_given=True, consent_version="1.0")
    services.students.create("S3", "Grace", "G2", consent_given=True, consent_version="1.0")
    start = datetime.now() - timedelta(minutes=30)
    sid = services.attendance.create_session("ML", start, group_name="G1", late_after_minutes=10, actor_id=admin_id)

    assert services.attendance.mark_observed(ada, sid, start, 0.7) is None        # not open yet
    services.attendance.open_session(sid, admin_id)
    assert services.attendance.mark_observed(ada, sid, start + timedelta(minutes=2), 0.7) == "present"
    assert services.attendance.mark_observed(ada, sid, start + timedelta(minutes=3), 0.7) is None   # once only
    assert services.attendance.mark_observed(alan, sid, start + timedelta(minutes=20), 0.7) == "late"

    df = services.attendance.records(sid)
    assert set(df["name"]) == {"Ada", "Alan"}      # Grace is in another group
    services.attendance.correct(sid, alan, "present", "Bus strike - agreed by tutor", admin_id)
    with pytest.raises(ValueError):
        services.attendance.correct(sid, alan, "present", "  ", admin_id)
    assert services.attendance.close_session(sid, admin_id) == 0
    df = services.attendance.records(sid).set_index("name")
    assert df.loc["Alan", "status"] == "present" and bool(df.loc["Alan", "corrected"])
    assert b"Ada" in services.attendance.export_csv(sid)
    assert services.attendance.export_excel(sid)[:2] == b"PK"
    actions = set(services.audit.dataframe()["action"])
    assert {"correct_attendance", "close_session", "open_session"} <= actions


def test_close_marks_absent(services, admin_id):
    services.students.create("S1", "Ada", consent_given=True, consent_version="1.0")
    sid = services.attendance.create_session("Lab", datetime.now())
    services.attendance.open_session(sid, admin_id)
    assert services.attendance.close_session(sid, admin_id) == 1
    assert services.attendance.records(sid)["status"].tolist() == ["absent"]


def test_review_queue_and_identity_resolution(services, admin_id):
    ada = services.students.create("S1", "Ada", consent_given=True, consent_version="1.0")
    sid = services.attendance.create_session("Lab", datetime.now())
    services.attendance.open_session(sid, admin_id)
    a1 = services.alerts.create(alert_type="face_needs_review", priority="low", reasons=["score 0.40"],
                                session_id=sid, candidate_student_id=ada, score=0.4)
    a2 = services.alerts.create(alert_type="object_visible", priority="low", reasons=["phone 6 s"], session_id=sid)
    assert services.alerts.pending_counts() == {"low": 2}
    assert services.alerts.resolve_identity(a1, ada, admin_id, services.attendance) == "present"
    services.alerts.dismiss(a2, admin_id, "student was checking the time")
    assert services.alerts.list("pending") == []
    assert services.attendance.records(sid).iloc[0]["status"] == "present"
    assert len(services.reports.alert_summary(date.today(), date.today())) == 2


@pytest.mark.parametrize("version", ["", "   ", None])
def test_student_requires_consent_version(services, version):
    with pytest.raises(ValueError, match="consent form"):
        services.students.create("S1", "Ada", consent_given=True, consent_version=version)
    assert services.students.list() == []


def test_correction_before_session_opens_only_allows_excused(services, admin_id):
    ada = services.students.create("S1", "Ada", consent_given=True, consent_version="1.0")
    sid = services.attendance.create_session("Lab", datetime.now() + timedelta(days=1))
    with pytest.raises(ValueError, match="not been opened"):
        services.attendance.correct(sid, ada, "present", "seen in the corridor", admin_id)
    services.attendance.correct(sid, ada, "excused", "medical appointment, agreed in advance", admin_id)
    services.attendance.open_session(sid, admin_id)
    assert services.attendance.close_session(sid, admin_id) == 0          # excused is not overwritten by absent
    assert services.attendance.records(sid).iloc[0]["status"] == "excused"


def test_correction_after_close_is_still_allowed(services, admin_id):
    ada = services.students.create("S1", "Ada", consent_given=True, consent_version="1.0")
    sid = services.attendance.create_session("Lab", datetime.now())
    services.attendance.open_session(sid, admin_id)
    services.attendance.close_session(sid, admin_id)
    services.attendance.correct(sid, ada, "present", "camera was off when she arrived", admin_id)
    assert services.attendance.records(sid).iloc[0]["status"] == "present"


def test_resolve_identity_is_atomic(services, admin_id, monkeypatch):
    ada = services.students.create("S1", "Ada", consent_given=True, consent_version="1.0")
    sid = services.attendance.create_session("Lab", datetime.now())
    services.attendance.open_session(sid, admin_id)
    a1 = services.alerts.create(alert_type="face_needs_review", priority="low", reasons=["score 0.40"],
                                session_id=sid, candidate_student_id=ada, score=0.4)

    def fail(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(services.alerts, "_apply_review", fail)
    with pytest.raises(RuntimeError):
        services.alerts.resolve_identity(a1, ada, admin_id, services.attendance)
    # the attendance correction was rolled back together with the failed review
    assert "correct_attendance" not in set(services.audit.dataframe()["action"])
    assert services.alerts.list("pending")[0]["id"] == a1


def test_resolve_identity_on_unopened_session_changes_nothing(services, admin_id):
    ada = services.students.create("S1", "Ada", consent_given=True, consent_version="1.0")
    sid = services.attendance.create_session("Lab", datetime.now() + timedelta(days=1))
    a1 = services.alerts.create(alert_type="face_needs_review", priority="low", reasons=["score 0.40"],
                                session_id=sid, candidate_student_id=ada, score=0.4)
    with pytest.raises(ValueError):
        services.alerts.resolve_identity(a1, ada, admin_id, services.attendance)
    assert services.alerts.list("pending")[0]["id"] == a1


def test_retention_keeps_attendance(services, admin_id):
    services.activity.log_segment(track_id=1, activity="walking", confidence=0.9,
                                  started_at=datetime.now() - timedelta(days=100),
                                  ended_at=datetime.now() - timedelta(days=100) + timedelta(seconds=30))
    services.zones.log(zone_name="Door", event_type="entry", track_id=1,
                       created_at=datetime.now() - timedelta(days=100))
    result = services.retention.purge(90, admin_id)
    assert result["activity_segments"] == 1 and result["zone_events"] == 1


def test_purge_is_audited_with_actor_and_source(services, admin_id):
    import json

    services.retention.purge(90, admin_id, source="purge_old_data.py")
    services.retention.purge(90)                                   # unattended scheduled run
    rows = services.audit.dataframe()
    rows = rows[rows["action"] == "purge_old_data"]
    who = {json.loads(d)["source"]: u for d, u in zip(rows["details"], rows["user"], strict=True)}
    assert who == {"purge_old_data.py": "admin", "dashboard": "system"}


def test_active_admin_id_only_accepts_active_admins(services, admin_id):
    assert services.users.active_admin_id("admin") == admin_id
    services.users.create("viewer1", "password123", "viewer")
    with pytest.raises(ValueError, match="only an admin"):
        services.users.active_admin_id("viewer1")
    with pytest.raises(ValueError, match="No active account"):
        services.users.active_admin_id("nobody")
    admin2 = services.users.create("admin2", "password123", "admin")
    services.users.set_active(admin2, False, admin_id)
    with pytest.raises(ValueError, match="No active account"):
        services.users.active_admin_id("admin2")


def test_exam_report_lists_observations_and_decisions(services, admin_id):
    from datetime import datetime

    sid = services.attendance.create_session("Exam", datetime.now())
    ada = services.students.create("S9", "Ada Lovelace", consent_given=True, consent_version="1.0")
    a1 = services.alerts.create(alert_type="leaning+close_person", priority="medium", session_id=sid,
                                reasons=["Leaning towards the left of the image for 9 s"], student_id=ada, track_id=2)
    services.alerts.create(alert_type="hand_raised", priority="low", session_id=sid, track_id=5,
                           reasons=["Hand raised for 3 s"])
    services.alerts.create(alert_type="head_down", priority="low", reasons=["other session"])  # not this session
    services.alerts.dismiss(a1, admin_id, "Stretching <b>")

    items = services.alerts.session_dataframe(sid)
    assert list(items["alert_type"]) == ["leaning+close_person", "hand_raised"]

    report = services.reports.exam_report_html(sid, show_names=True)
    assert "Leaning to one side + Another person very close" in report
    assert "Ada Lovelace" in report and "Unidentified person (camera label 5)" in report
    assert "Dismissed - nothing of concern" in report and "1 item not yet reviewed" in report
    assert "Stretching &lt;b&gt;" in report                               # reviewer text is escaped
    hidden = services.reports.exam_report_html(sid, show_names=False)
    assert "Ada Lovelace" not in hidden and "Registered student" in hidden
    for word in ("cheat", "suspicious", "violation"):
        assert word not in report.lower()
    with pytest.raises(ValueError):
        services.reports.exam_report_html(99999)


def test_delete_test_review_items_rules(services, admin_id, tmp_path):
    from shr.config import resolve_path

    snap_dir = services.retention.snapshot_dir
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap = snap_dir / "test_item.jpg"
    snap.write_bytes(b"x")
    outside = tmp_path / "not_a_snapshot.jpg"
    outside.write_bytes(b"x")

    test1 = services.alerts.create(alert_type="hand_raised", priority="low", reasons=["Hand raised for 3 s"],
                                   snapshot_path=str(snap))
    test2 = services.alerts.create(alert_type="head_down", priority="low", reasons=["Looking down for 16 s"],
                                   snapshot_path=str(outside))
    real = services.alerts.create(alert_type="object_visible", priority="low", reasons=["phone 6 s"])
    pending = services.alerts.create(alert_type="leaning", priority="low", reasons=["Leaning 9 s"])
    noted = services.alerts.create(alert_type="leaning", priority="low", reasons=["Leaning 9 s"])
    for a in (test1, test2, real):
        services.alerts.dismiss(a, admin_id, "test")
    services.alerts.add_note(noted, "Saw it", admin_id)

    with pytest.raises(ValueError, match="reason"):
        services.retention.delete_test_review_items([test1], "  ", admin_id)
    with pytest.raises(ValueError, match="at least one"):
        services.retention.delete_test_review_items([], "Camera test", admin_id)
    with pytest.raises(ValueError, match="pending"):
        services.retention.delete_test_review_items([test1, pending], "Camera test", admin_id)
    with pytest.raises(ValueError, match="noted"):
        services.retention.delete_test_review_items([noted], "Camera test", admin_id)
    assert len(services.alerts.list(status="dismissed")) == 3            # a refused request deletes nothing

    done = services.retention.delete_test_review_items([test1, test2], "Camera test on 12 Dec", admin_id)
    assert done == {"review_items": 2, "snapshot_files": 1}
    assert not snap.exists() and outside.exists()                       # never deletes outside the folder
    assert {a["id"] for a in services.alerts.list(status="all")} == {real, pending, noted}

    audit = services.audit.dataframe()
    row = audit[audit["action"] == "delete_test_review_items"].iloc[0]
    assert "Camera test on 12 Dec" in row["details"] and str(test1) in row["details"]
    assert "dismiss_alert" in set(audit["action"])                      # earlier decisions stay in the log
    assert resolve_path(str(snap)) is not None


def test_delete_student_erases_and_unlinks(services, admin_id):
    ada = services.students.create("P01", "Ada Lovelace", consent_given=True, consent_version="1.0")
    alan = services.students.create("P02", "Alan Turing", consent_given=True, consent_version="1.0")
    emb = np.ones(128, np.float32) / np.sqrt(128)
    services.students.add_templates(ada, [emb] * 3, "sface_2021dec")
    services.students.add_templates(alan, [emb] * 3, "sface_2021dec")
    sid = services.attendance.create_session("Lab", datetime.now() - timedelta(minutes=1))
    services.attendance.open_session(sid, admin_id)
    services.attendance.mark_observed(ada, sid, datetime.now(), 0.8)
    services.attendance.mark_observed(alan, sid, datetime.now(), 0.8)
    alert = services.alerts.create(alert_type="head_down", priority="low", reasons=["Looking down"], student_id=ada)
    services.alerts.create(alert_type="face_needs_review", priority="low", reasons=["score"],
                           candidate_student_id=ada)
    services.zones.log(zone_name="Main door", event_type="entry", track_id=1, student_id=ada)

    assert services.students.erasure_preview(ada) == {"face_templates": 3, "attendance_records": 1,
                                                      "review_items": 2, "activity_segments": 0, "zone_events": 1}
    with pytest.raises(ValueError, match="reason"):
        services.students.delete_student(ada, "", "P01", admin_id)
    with pytest.raises(ValueError, match="student code"):
        services.students.delete_student(ada, "Consent withdrawn", "P02", admin_id)
    assert ada in {s["id"] for s in services.students.list()}            # refused: nothing changed

    # An entry written by the older code, which still copied the code and name into the audit log.
    services.audit.log(admin_id, "create_student", "student", ada, {"code": "P01", "consent_version": "1.0"})
    services.audit.log(admin_id, "legacy_note", "student", ada, {"full_name": "Ada Lovelace"})
    services.audit.log(admin_id, "create_student", "student", alan, {"code": "P02"})   # someone else: untouched

    done = services.students.delete_student(ada, "Consent withdrawn", "P01", admin_id)
    assert done == {"face_templates": 3, "attendance_records": 1, "review_items_unlinked": 2,
                    "activity_segments_unlinked": 0, "zone_events_unlinked": 1, "earlier_audit_entries_redacted": 2}
    audit = services.audit.dataframe()
    assert not audit["details"].fillna("").str.contains("P01|Ada", regex=True).any()
    assert audit["details"].fillna("").str.contains("P02").any()
    assert {"create_student", "legacy_note"} <= set(audit[audit["entity_id"] == str(ada)]["action"])  # entries kept
    assert {s["id"] for s in services.students.list(include_inactive=True)} == {alan}
    assert [t[0] for t in services.students.gallery_templates()] == [alan] * 3
    assert list(services.attendance.records(sid)["student_id"]) == [alan]
    kept = next(a for a in services.alerts.list(status="all") if a["id"] == alert)
    assert kept["student_id"] is None and kept["student"] is None       # item kept, person unlinked

    row = services.audit.dataframe().query("action == 'delete_student'").iloc[0]
    assert "Consent withdrawn" in row["details"]
    assert "Ada" not in row["details"] and "P01" not in row["details"]  # the audit log does not undo erasure
    with pytest.raises(ValueError, match="not found"):
        services.students.delete_student(ada, "again please", "P01", admin_id)


def test_update_student_details(services, admin_id):
    ada = services.students.create("P01", "Ada Lovelace", "G1", consent_given=True, consent_version="1.0")
    services.students.create("P02", "Alan Turing", consent_given=True, consent_version="1.0")
    with pytest.raises(ValueError, match="required"):
        services.students.update_details(ada, student_code=" ", full_name="Ada", group_name=None, actor_id=admin_id)
    with pytest.raises(ValueError, match="already has the code P02"):
        services.students.update_details(ada, student_code="P02", full_name="Ada Lovelace", group_name="G1",
                                         actor_id=admin_id)
    assert services.students.update_details(ada, student_code="P01", full_name="Ada Lovelace", group_name="G1",
                                            actor_id=admin_id) == []          # nothing changed: no audit entry
    changed = services.students.update_details(ada, student_code=" P10 ", full_name="Ada King", group_name="",
                                               actor_id=admin_id)
    assert changed == ["student_code", "full_name", "group"]
    row = next(s for s in services.students.list() if s["id"] == ada)
    assert (row["student_code"], row["full_name"], row["group"], row["consent_version"]) == \
        ("P10", "Ada King", None, "1.0")
    edits = services.audit.dataframe().query("action == 'edit_student'")
    assert len(edits) == 1 and "Ada" not in edits.iloc[0]["details"]



def test_enrolment_does_not_copy_code_or_name_into_audit(services, admin_id):
    sid = services.students.create("P07", "Grace Hopper", consent_given=True, consent_version="1.0", actor_id=admin_id)
    row = services.audit.dataframe().query("action == 'create_student'").iloc[0]
    assert row["entity_id"] == str(sid) and "P07" not in row["details"] and "Grace" not in row["details"]
