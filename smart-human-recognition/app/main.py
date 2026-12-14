"""Streamlit dashboard entry point.

Run from the project folder:
    streamlit run app/main.py

Pages live in app/views/. The menu only shows the pages your role may use.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from shr.ui.common import ROLE_RANK, apply_style, current_user, get_services, settings  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
VIEWS = Path(__file__).resolve().parent / "views"

st.set_page_config(page_title="Smart Human Recognition", page_icon=str(ASSETS / "icon.svg"), layout="wide")
apply_style()
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
if settings().demo_mode:
    st.sidebar.warning("**Online demo.** Everyone here is fictional. The camera is off and no face data "
                       "is stored.", icon=":material/science:")


def sign_out() -> None:
    st.session_state.pop("user", None)
    st.rerun()


user = current_user()
if user is None:
    nav = st.navigation([st.Page(VIEWS / "login.py", title="Sign in", icon=":material/login:")])
else:
    rank = ROLE_RANK.get(user["role"], 0)
    services = get_services()
    pending = sum(services.alerts.pending_counts().values())
    open_now = services.attendance.open_sessions()
    monitor = [st.Page(VIEWS / "overview.py", title="Overview", icon=":material/dashboard:", default=True)]
    if rank >= ROLE_RANK["reviewer"]:
        monitor += [
            st.Page(VIEWS / "live_view.py", title="Live view", icon=":material/videocam:"),
            st.Page(VIEWS / "review_queue.py", title=f"Review queue ({pending})" if pending else "Review queue",
                    icon=":material/fact_check:", url_path="review_queue"),
            st.Page(VIEWS / "exam.py", title="Exam view", icon=":material/assignment:"),
        ]
    records = [
        st.Page(VIEWS / "attendance.py", title="Attendance", icon=":material/how_to_reg:"),
        st.Page(VIEWS / "activity.py", title="Activity timeline", icon=":material/timeline:"),
        st.Page(VIEWS / "zones.py", title="Zone history", icon=":material/fence:"),
        st.Page(VIEWS / "reports.py", title="Reports", icon=":material/summarize:"),
    ]
    sections = {"Monitor": monitor, "Records": records}
    if rank >= ROLE_RANK["admin"]:
        sections["Administration"] = [
            st.Page(VIEWS / "enrollment.py", title="Face enrolment", icon=":material/face:"),
            st.Page(VIEWS / "admin.py", title="Users, audit & data", icon=":material/admin_panel_settings:"),
        ]
    sections["Account"] = [st.Page(sign_out, title="Sign out", icon=":material/logout:", url_path="sign-out")]
    nav = st.navigation(sections)
    with st.sidebar:
        st.space("small")
        with st.container(border=True):
            if open_now:
                st.markdown(f":green[:material/radio_button_checked:] **Session open**  \n{open_now[0]['name']}"
                            + (f" (+{len(open_now) - 1} more)" if len(open_now) > 1 else ""))
            else:
                st.markdown(":gray[:material/radio_button_unchecked:] **No session open**")
            st.markdown(f":orange[:material/flag:] **{pending}** item{'s' if pending != 1 else ''} to review"
                        if pending else ":green[:material/task_alt:] Nothing to review")
        with st.container(border=True):
            st.markdown(f":material/account_circle: **{user['username']}**  \n"
                        f":gray[{user['role'].capitalize()} account]")

nav.run()
