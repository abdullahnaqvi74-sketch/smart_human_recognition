"""Sign-in page (Phase 10). On the very first run it creates the first administrator."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from shr.ui.common import get_services

services = get_services()

ICON = Path(__file__).resolve().parents[1] / "assets" / "icon.svg"
icon_uri = "data:image/svg+xml;base64," + base64.b64encode(ICON.read_bytes()).decode() if ICON.exists() else ""

st.space("large")
_, mid, _ = st.columns([1, 1.25, 1])
with mid:
    img = f"<img src='{icon_uri}' alt=''>" if icon_uri else ""
    st.markdown(
        f"<div class='shr-brand'>{img}"
        "<div><h1>Smart Human Recognition</h1><p>Attendance &amp; activity monitoring</p></div></div>",
        unsafe_allow_html=True,
    )
    st.space("small")
    with st.container(border=True):
        if services.users.count() == 0:
            st.markdown("#### Create the first administrator")
            st.caption("No accounts exist yet. This account can add other users later.")
            with st.form("first_admin", border=False):
                username = st.text_input("Username")
                password = st.text_input("Password (at least 8 characters)", type="password")
                password2 = st.text_input("Repeat password", type="password")
                if st.form_submit_button("Create administrator", type="primary", width="stretch"):
                    if password != password2:
                        st.error("The passwords do not match.")
                    else:
                        try:
                            services.users.create(username, password, "admin")
                            st.session_state["user"] = services.users.authenticate(username, password)
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
        else:
            st.markdown("#### Sign in")
            st.caption("Use the account your administrator gave you.")
            with st.form("login", border=False):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", type="primary", width="stretch"):
                    user = services.users.authenticate(username, password)
                    if user:
                        st.session_state["user"] = user
                        st.rerun()
                    else:
                        st.error("Incorrect username or password.")
    st.caption(":material/lock: Only consenting, enrolled students are recognised. Face photos are never stored, "
               "only encrypted templates.")
