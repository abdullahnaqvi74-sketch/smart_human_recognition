"""Review queue (Phase 9): a person looks at each flagged item and decides."""

from __future__ import annotations

import math

import streamlit as st

from shr.services.alerts import ALERT_STATUSES, IDENTITY_TYPES
from shr.ui.common import (
    PRIORITY_ICON,
    REVIEW_STATUS_BADGE,
    fmt_dt,
    get_services,
    has_role,
    indicator_icon,
    indicator_label,
    page_header,
    require_role,
    review_notice,
    settings,
    snapshot_path,
)

user = require_role("reviewer")
services = get_services()
cfg = settings()
PAGE_SIZE = 10
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

pending_counts = services.alerts.pending_counts()
page_header("Review queue", "Items flagged for a person to look at. Dismiss, annotate or confirm each one.",
            aside=f"{sum(pending_counts.values())} pending")
review_notice()

# ---- Pending summary -----------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Pending", sum(pending_counts.values()), border=True, icon=":material/inbox:")
c2.metric("High", pending_counts.get("high", 0), border=True, icon=":material/priority_high:")
c3.metric("Medium", pending_counts.get("medium", 0), border=True, icon=":material/drag_handle:")
c4.metric("Low", pending_counts.get("low", 0), border=True, icon=":material/low_priority:")

# ---- Filters -------------------------------------------------------------------------------------
with st.container(border=True):
    f1, f2 = st.columns([1.3, 1])
    status = f1.segmented_control("Show", ["pending", *[s for s in ALERT_STATUSES if s != "pending"], "all"],
                                  default="pending", format_func=str.capitalize, key="rq_status") or "pending"
    sort = f2.segmented_control("Sort", ["Newest", "Oldest", "Priority"], default="Newest", key="rq_sort") or "Newest"
    items = services.alerts.list(status=status, limit=500)
    types = sorted({p for a in items for p in a["alert_type"].split("+")})
    g1, g2, g3 = st.columns([1, 1.6, 1])
    prios = g1.pills("Priority", ["high", "medium", "low"], selection_mode="multi", format_func=str.capitalize,
                     key="rq_prio")
    kinds = g2.pills("Indicator", types, selection_mode="multi", format_func=indicator_label, key="rq_kind")
    search = g3.text_input("Search", placeholder="Reason, note or ID", key="rq_search",
                           label_visibility="visible").strip().lower()

if prios:
    items = [a for a in items if a["priority"] in prios]
if kinds:
    items = [a for a in items if set(a["alert_type"].split("+")) & set(kinds)]
if search:
    items = [a for a in items if search in " ".join(
        [str(a["id"]), *a["reasons"], a["reviewer_note"] or "", a["alert_type"]]).lower()]
if sort == "Oldest":
    items = sorted(items, key=lambda a: a["created_at"])
elif sort == "Priority":
    items = sorted(items, key=lambda a: (PRIORITY_ORDER.get(a["priority"], 9), -a["id"]))

if status == "dismissed" and has_role(user, "admin") and items:
    with st.expander("Delete test items", icon=":material/delete_sweep:"):
        st.caption("Permanently delete dismissed items that were made while testing (and their snapshots). "
                   "Pending, noted and resolved items cannot be deleted here. The deletion itself is kept in "
                   "the audit log with your reason.")
        options = {a["id"]: f"#{a['id']} · {fmt_dt(a['created_at'])} · {indicator_label(a['alert_type'])}"
                            + (f" · “{a['reviewer_note']}”" if a["reviewer_note"] else "") for a in items}
        picked = st.multiselect("Items to delete", list(options), format_func=options.get, key="del_ids",
                                placeholder="Choose the test items")
        # A callback, because a widget's value cannot be changed after it has been drawn in this run.
        st.button("Select all shown", key="del_all", type="tertiary",
                  on_click=lambda: st.session_state.update(del_ids=list(options)))
        reason = st.text_input("Reason", key="del_reason", placeholder="e.g. Test data from camera setup")
        sure = st.checkbox(f"I understand {len(picked)} item{'s' if len(picked) != 1 else ''} will be deleted "
                           "permanently.", key="del_confirm", disabled=not picked)
        if st.button("Delete permanently", type="primary", icon=":material/delete_forever:", key="del_go",
                     disabled=not (picked and sure and reason.strip())):
            try:
                done = services.retention.delete_test_review_items(picked, reason, user["id"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                for k in ("del_ids", "del_reason", "del_confirm"):
                    st.session_state.pop(k, None)
                st.toast(f"Deleted {done['review_items']} item(s) and {done['snapshot_files']} snapshot(s).",
                         icon=":material/delete_forever:")
                st.rerun()

if not items:
    st.success("Nothing to review." if status == "pending" and not (prios or kinds or search) else
               "No items match these filters.", icon=":material/task_alt:")
    st.stop()

pages = math.ceil(len(items) / PAGE_SIZE)
top_l, top_r = st.columns([3, 1], vertical_alignment="center")
top_l.caption(f"{len(items)} item{'s' if len(items) != 1 else ''}")
page = top_r.number_input("Page", 1, pages, 1, key="rq_page") if pages > 1 else 1
shown = items[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]

students = {s["id"]: f"{s['full_name']} ({s['student_code']})" for s in services.students.list()}


@st.dialog("Snapshot", width="large")
def show_snapshot(path: str, caption: str) -> None:
    st.image(path, caption=caption, width="stretch")


for a in shown:
    with st.container(border=True):
        img_col, body = st.columns([1, 3])
        snap = snapshot_path(a["snapshot_path"])
        if snap:
            img_col.image(str(snap), width=200)
            if img_col.button("Enlarge", key=f"zoom_{a['id']}", icon=":material/zoom_in:", type="tertiary"):
                show_snapshot(str(snap), f"Item #{a['id']} · {fmt_dt(a['created_at'])}")
        else:
            img_col.markdown(f"<div style='font-size:3rem;opacity:.35;text-align:center;padding-top:12px'>"
                             f"#{a['id']}</div>", unsafe_allow_html=True)
            img_col.caption("No snapshot")
        body.markdown(f"{indicator_icon(a['alert_type'])} **{indicator_label(a['alert_type'])}** &nbsp; "
                      f"{PRIORITY_ICON.get(a['priority'], a['priority'])} "
                      f"{REVIEW_STATUS_BADGE.get(a['status'], a['status'])}")
        body.caption(f"#{a['id']} · {fmt_dt(a['created_at'])} · track {a['track_id'] or '-'}"
                     + (f" · seat {a['seat']}" if a.get("seat") else "")
                     + (f" · session {a['session_id']}" if a["session_id"] else ""))
        for r in a["reasons"]:
            body.markdown(f"- {r}")
        if a["student"]:
            who = a["student"] if cfg.processing.show_names else "Registered student"
        elif a["candidate"]:
            who = f"possible match: {a['candidate']} (score {a['score']:.2f})"
        else:
            who = "not identified"
        body.caption(f"Person: {who}")
        if a["status"] != "pending":
            body.caption(f"Reviewed {fmt_dt(a['reviewed_at'])}" + (f" · “{a['reviewer_note']}”"
                                                                    if a["reviewer_note"] else ""))
            continue

        note = body.text_input("Note", key=f"note_{a['id']}", placeholder="What did you see?")
        if a["alert_type"] in IDENTITY_TYPES:
            options = [None] + list(students)
            default = options.index(a["candidate_student_id"]) if a["candidate_student_id"] in students else 0
            choice = body.selectbox("Who is this?", options, index=default, key=f"who_{a['id']}",
                                    format_func=lambda k: "Unknown / not enrolled" if k is None else students[k])
            c1, c2 = body.columns(2)
            if c1.button("Confirm", key=f"confirm_{a['id']}", type="primary", icon=":material/check:",
                         width="stretch"):
                try:
                    result = services.alerts.resolve_identity(a["id"], choice, user["id"], services.attendance, note)
                    st.toast(f"Saved. Attendance marked {result}." if result else "Saved.", icon=":material/check:")
                    st.rerun()
                except ValueError as exc:  # e.g. the session has not been opened yet
                    body.error(str(exc))
            if c2.button("Dismiss", key=f"dismiss_{a['id']}", icon=":material/close:", width="stretch"):
                services.alerts.dismiss(a["id"], user["id"], note)
                st.toast("Dismissed.", icon=":material/close:")
                st.rerun()
        else:
            c1, c2 = body.columns(2)
            if c1.button("Dismiss (nothing of concern)", key=f"dismiss_{a['id']}", icon=":material/close:",
                         width="stretch"):
                services.alerts.dismiss(a["id"], user["id"], note)
                st.toast("Dismissed.", icon=":material/close:")
                st.rerun()
            if c2.button("Save note", key=f"noted_{a['id']}", icon=":material/edit_note:", width="stretch"):
                try:
                    services.alerts.add_note(a["id"], note, user["id"])
                    st.toast("Note saved.", icon=":material/edit_note:")
                    st.rerun()
                except ValueError as exc:
                    body.error(str(exc))
