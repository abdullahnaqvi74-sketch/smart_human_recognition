"""Administration: users and roles, audit log, and data retention."""

import pandas as pd
import plotly.express as px
import streamlit as st

from shr.services.users import ROLES
from shr.ui.common import get_services, page_header, require_role, settings, show_table, style_fig

user = require_role("admin")
services = get_services()
cfg = settings()

page_header("Users, audit & data", "Manage accounts and roles, read the audit log and clean up old monitoring data.")
tab_users, tab_audit, tab_data = st.tabs([":material/group: Users", ":material/history: Audit log",
                                          ":material/auto_delete: Data retention"])

with tab_users:
    users = services.users.list()
    udf = pd.DataFrame(users)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accounts", len(users), border=True, icon=":material/group:")
    for col, role_name, icon in [(m2, "admin", ":material/shield_person:"), (m3, "reviewer", ":material/fact_check:"),
                                 (m4, "viewer", ":material/visibility:")]:
        col.metric(f"{role_name.capitalize()}s", sum(1 for u in users if u["role"] == role_name and u["active"]),
                   border=True, icon=icon)
    if udf.empty:
        st.caption("No users.")
    else:
        st.dataframe(udf.drop(columns=["id"]), hide_index=True, column_config={
            "username": "Username", "role": "Role",
            "active": st.column_config.CheckboxColumn("Active"),
            "created_at": st.column_config.DatetimeColumn("Created", format="D MMM YYYY"),
            "last_login_at": st.column_config.DatetimeColumn("Last sign-in", format="D MMM YYYY, HH:mm")})
    c1, c2 = st.columns(2)
    with c1, st.form("new_user", clear_on_submit=True):
        st.markdown("#### :material/person_add: Add a user")
        username = st.text_input("Username")
        password = st.text_input("Temporary password (8+ characters)", type="password")
        role = st.selectbox("Role", ROLES, help="viewer: read only - reviewer: live view, sessions, review queue - "
                                                "admin: everything")
        if st.form_submit_button("Create user", type="primary"):
            try:
                services.users.create(username, password, role, actor_id=user["id"])
                st.success(f"Created {username}.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with c2, st.container(border=True):
        st.markdown("#### :material/manage_accounts: Change a user")
        options = {u["id"]: f"{u['username']} ({u['role']}{', inactive' if not u['active'] else ''})" for u in users}
        uid = st.selectbox("User", list(options), format_func=options.get)
        chosen = next(u for u in users if u["id"] == uid)
        new_role = st.selectbox("Role", ROLES, index=ROLES.index(chosen["role"]), key="change_role")
        role_changed = new_role != chosen["role"]
        confirm_role = st.checkbox(f"Change {chosen['username']}'s role from {chosen['role']} to {new_role}.",
                                   key=f"confirm_role_{uid}_{new_role}", disabled=not role_changed)
        if st.button("Save role", disabled=not (role_changed and confirm_role)):
            try:
                services.users.set_role(uid, new_role, user["id"])
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if chosen["active"]:
            confirm_deactivate = st.checkbox(f"{chosen['username']} will no longer be able to sign in.",
                                             key=f"confirm_deactivate_{uid}")
            deactivate_clicked = st.button("Deactivate", disabled=not confirm_deactivate)
        else:
            deactivate_clicked = st.button("Reactivate")
        if deactivate_clicked:
            try:
                services.users.set_active(uid, not chosen["active"], user["id"])
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        new_pw = st.text_input("New password", type="password", key="reset_pw")
        if st.button("Reset password"):
            try:
                services.users.reset_password(uid, new_pw, user["id"])
                st.success("Password changed.")
            except ValueError as exc:
                st.error(str(exc))

with tab_audit:
    st.caption("Every sign-in, enrolment, correction, review decision and deletion is recorded here.")
    df = services.audit.dataframe()
    if df.empty:
        st.caption("The audit log is empty.")
    else:
        f1, f2, f3 = st.columns([1.2, 1, 1])
        picked = f1.multiselect("Filter actions", sorted(df["action"].unique()), placeholder="All actions")
        who = f2.multiselect("Users", sorted(df["user"].unique()), placeholder="Everyone")
        query = f3.text_input("Search details", placeholder="e.g. a session name").strip().lower()
        view = df
        if picked:
            view = view[view["action"].isin(picked)]
        if who:
            view = view[view["user"].isin(who)]
        if query:
            view = view[view["details"].fillna("").astype(str).str.lower().str.contains(query, regex=False)]
        if not view.empty:
            with st.container(border=True):
                daily = (view.assign(day=pd.to_datetime(view["time"]).dt.date)
                         .groupby(["day", "action"]).size().reset_index(name="entries"))
                fig = px.bar(daily, x="day", y="entries", color="action")
                fig.update_layout(xaxis_title=None, yaxis_title="Entries", bargap=0.3)
                st.plotly_chart(style_fig(fig, height=260), width="stretch")
        st.caption(f"{len(view)} of {len(df)} entries")
        show_table(view, "No entries match these filters.", column_config={
            "time": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm:ss")})
        st.download_button("Download audit log (CSV)", view.to_csv(index=False).encode(), "audit_log.csv",
                           "text/csv", icon=":material/download:")

with tab_data:
    st.markdown("#### :material/auto_delete: Delete old monitoring data")
    st.write("Removes review items (and their snapshot images), activity segments and zone events older than the "
             "number of days below. Attendance records and the audit log are kept.")
    days = st.number_input("Keep the last N days", 1, 3650, cfg.privacy.retention_days)
    confirm = st.checkbox("I understand this cannot be undone.")
    if st.button("Delete old data", type="primary", disabled=not confirm):
        result = services.retention.purge(int(days), user["id"])
        st.success("Deleted: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in result.items()))
    st.caption("To delete one student's face templates, use Face enrolment > Enrolled students.")
