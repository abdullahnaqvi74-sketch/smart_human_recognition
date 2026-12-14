"""Shared helpers for the Streamlit dashboard: services, login checks and small widgets."""

from __future__ import annotations

import html
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from shr.alerts.labels import INDICATOR_LABEL, indicator_label  # noqa: F401  (re-exported for the pages)
from shr.config import Settings, get_settings, resolve_path
from shr.services import Services

ROLE_RANK = {"viewer": 1, "reviewer": 2, "admin": 3}
PRIORITY_ICON = {"high": ":red-badge[High]", "medium": ":orange-badge[Medium]", "low": ":blue-badge[Low]"}

# Attendance statuses as coloured badges; colours match STATUS_COLOURS in charts.
STATUS_BADGE = {"present": ":green-badge[Present]", "late": ":orange-badge[Late]", "absent": ":red-badge[Absent]",
                "excused": ":blue-badge[Excused]", "not seen yet": ":gray-badge[Not seen yet]"}
STATUS_COLOURS = {"present": "#0d7a6f", "late": "#f2a541", "absent": "#d1495b", "excused": "#3c6e91",
                  "not seen yet": "#a9b8b5"}
SESSION_BADGE = {"scheduled": ":blue-badge[Scheduled]", "open": ":green-badge[:material/radio_button_checked: Open]",
                 "closed": ":gray-badge[Closed]"}
REVIEW_STATUS_BADGE = {"pending": ":orange-badge[Pending]", "dismissed": ":gray-badge[Dismissed]",
                       "noted": ":blue-badge[Noted]", "resolved": ":green-badge[Resolved]"}

INDICATOR_ICON = {
    "object_visible": ":material/smartphone:", "head_turned": ":material/u_turn_left:",
    "head_down": ":material/arrow_downward:", "unrecognised_person": ":material/person_search:",
    "restricted_zone": ":material/block:", "face_needs_review": ":material/face:",
    "identity_conflict": ":material/group:", "hand_raised": ":material/back_hand:",
    "leaning": ":material/accessibility_new:", "hands_hidden": ":material/do_not_touch:",
    "close_person": ":material/people:", "seat_empty": ":material/event_seat:",
}

# Page files, relative to app/main.py, for the "go to" buttons.
PAGE_FILES = {
    "overview": "views/overview.py", "live": "views/live_view.py", "review": "views/review_queue.py",
    "attendance": "views/attendance.py", "activity": "views/activity.py", "zones": "views/zones.py",
    "reports": "views/reports.py", "exam": "views/exam.py", "enrol": "views/enrollment.py", "admin": "views/admin.py",
}

_CSS = """
<style>
/* Streamlit's toolbar is fixed over the top ~3.75rem of the page: start content below it. */
.block-container{padding-top:4.75rem;padding-bottom:3rem;max-width:1280px;animation:shr-fade .35s ease-out}
.shr-head h1,.shr-hero h1,.shr-brand h1{overflow:visible;line-height:1.25 !important;padding:.1em 0 !important}
@keyframes shr-fade{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
[data-testid="stAppDeployButton"]{display:none}
[data-testid="stMetric"]{transition:transform .15s ease, box-shadow .15s ease}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 6px 18px rgba(13,122,111,.12)}
[data-testid="stMetricLabel"] p{font-weight:600;opacity:.8}
.stButton button,.stDownloadButton button{transition:transform .12s ease}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-1px)}
.shr-hero{border-radius:16px;padding:22px 26px;margin-bottom:18px;color:#eafaf6;
  background:radial-gradient(circle at 85% 20%,rgba(95,224,203,.35),transparent 45%),
  linear-gradient(120deg,#0c3b37 0%,#0d7a6f 100%)}
.shr-hero h1{color:#fff;margin:0;font-size:clamp(1.6rem,3vw,2.1rem);font-weight:800;letter-spacing:-.02em}
.shr-hero p{margin:6px 0 0;opacity:.85}
.shr-hero .shr-chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.shr-hero .shr-chip{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.22);
  padding:4px 12px;border-radius:999px;font-size:.85rem;white-space:nowrap}
.shr-steps{display:flex;gap:6px;margin:4px 0 14px}
.shr-steps div{flex:1;height:6px;border-radius:4px;background:rgba(128,128,128,.22)}
.shr-steps div.on{background:#0d7a6f}
.shr-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap;
  padding-bottom:14px;margin-bottom:18px;border-bottom:1px solid rgba(128,128,128,.22)}
.shr-head h1{font-size:clamp(1.7rem,3vw,2.2rem);letter-spacing:-.02em;font-weight:800;margin:0}
.shr-head p{margin:6px 0 0;opacity:.72;font-size:1rem;max-width:70ch}
.shr-head .shr-aside{font-size:.9rem;opacity:.72;white-space:nowrap;padding-top:6px}
[data-testid="stMetric"]{padding:14px 18px}
[data-testid="stMetricValue"]{font-weight:800;letter-spacing:-.02em}
.shr-empty{padding:26px 20px;text-align:center;opacity:.8}
.shr-empty b{display:block;font-size:1.05rem;margin-bottom:4px}
.shr-brand{display:flex;align-items:center;gap:12px;margin-bottom:6px}
.shr-brand img{width:46px;height:46px}
.shr-brand h1{font-size:1.75rem;font-weight:800;letter-spacing:-.02em;margin:0}
.shr-brand p{margin:2px 0 0;opacity:.7;font-size:.95rem}
</style>
"""


def apply_style() -> None:
    """Shared page styling (call once per run, from app/main.py)."""
    st.html(_CSS)


def page_header(title: str, subtitle: str | None = None, aside: str | None = None) -> None:
    """Consistent page title block: title, one-line description, and an optional note on the right."""
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    side = f"<div class='shr-aside'>{html.escape(aside)}</div>" if aside else ""
    st.markdown(f"<div class='shr-head'><div><h1>{html.escape(title)}</h1>{sub}</div>{side}</div>",
                unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: list[str] | None = None) -> None:
    """A coloured banner for the landing page, with small information chips."""
    chip_html = "".join(f"<span class='shr-chip'>{html.escape(c)}</span>" for c in chips or [])
    st.markdown(f"<div class='shr-hero'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>"
                f"<div class='shr-chips'>{chip_html}</div></div>", unsafe_allow_html=True)


def step_bar(done: int, total: int) -> None:
    """A row of small bars showing progress through a multi-step task."""
    bars = "".join(f"<div class='{'on' if i < done else ''}'></div>" for i in range(total))
    st.markdown(f"<div class='shr-steps'>{bars}</div>", unsafe_allow_html=True)


def go_button(label: str, page: str, icon: str | None = None, key: str | None = None, **kwargs) -> None:
    """A button that opens another dashboard page (see PAGE_FILES)."""
    if st.button(label, icon=icon, key=key or f"go_{page}_{label}", **kwargs):
        st.switch_page(PAGE_FILES[page])


def indicator_icon(alert_type: str) -> str:
    return INDICATOR_ICON.get(alert_type.split("+")[0], ":material/flag:")


def date_range_picker(label: str, default_days: int, key: str):
    """Quick presets (Today / 7 / 30 / 90 days) plus a custom range. Returns (start, end) dates."""
    presets = {"Today": 0, "7 days": 6, "30 days": 29, "90 days": 89, "Custom": None}
    default = next((k for k, v in presets.items() if v == default_days - 1), "Custom")
    choice = st.segmented_control(label, list(presets), default=default, key=f"{key}_preset") or default
    today = date.today()
    if presets[choice] is not None:
        return today - timedelta(days=presets[choice]), today
    picked = st.date_input("Custom range", value=(today - timedelta(days=default_days - 1), today),
                           key=f"{key}_custom")
    return picked if isinstance(picked, tuple) and len(picked) == 2 else (today, today)


def empty_state(title: str, hint: str) -> None:
    """A friendly, centred message for a section with no data yet."""
    with st.container(border=True):
        st.markdown(f"<div class='shr-empty'><b>{html.escape(title)}</b>{html.escape(hint)}</div>",
                    unsafe_allow_html=True)


def style_fig(fig, height: int | None = None):
    """Make a Plotly figure match the dashboard: theme font, transparent background, light grid, top legend."""
    fig.update_layout(
        font=dict(family="Figtree, Segoe UI, sans-serif", size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=36, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_family="Figtree, Segoe UI, sans-serif"),
    )
    fig.update_xaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    if height:
        fig.update_layout(height=height)
    return fig


@st.cache_resource(show_spinner=False)
def get_services() -> Services:
    """One Services object (database connection) shared by every page and user."""
    return Services(get_settings())


def settings() -> Settings:
    return get_settings()


def current_user() -> dict | None:
    return st.session_state.get("user")


def has_role(user: dict | None, role: str) -> bool:
    return bool(user) and ROLE_RANK.get(user["role"], 0) >= ROLE_RANK[role]


def require_role(role: str = "viewer") -> dict:
    """Stop the page unless the signed-in user has at least this role."""
    user = current_user()
    if user is None:
        st.warning("Please sign in first.")
        st.stop()
    if not has_role(user, role):
        st.error(f"This page needs the '{role}' role. Ask an administrator for access.")
        st.stop()
    return user


def review_notice() -> None:
    st.info("**Alerts are prompts to look, not evidence.** Looking sideways, looking down, moving or holding a "
            "phone all have innocent explanations. Review each item and dismiss or annotate it. "
            "The system never decides misconduct.", icon=":material/info:")


def status_badge(status: str) -> str:
    """Markdown badge for an attendance status (falls back to the plain word)."""
    return STATUS_BADGE.get(str(status), str(status))


def fmt_dt(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if isinstance(value, datetime):
        return value.strftime("%d %b %Y %H:%M")
    return str(value)


def session_label(s: dict) -> str:
    room = f" - {s['room']}" if s.get("room") else ""
    return f"{s['name']}{room} ({fmt_dt(s['scheduled_start'])}, {s['status']})"


def show_table(df: pd.DataFrame, empty_message: str, **kwargs) -> None:
    if df is None or df.empty:
        st.caption(empty_message)
    else:
        st.dataframe(df, hide_index=True, **kwargs)


def snapshot_path(rel: str | None):
    p = resolve_path(rel) if rel else None
    return p if p is not None and p.exists() else None
