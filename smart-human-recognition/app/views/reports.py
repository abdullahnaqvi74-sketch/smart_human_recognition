"""Reports: attendance rates, review items and activity for a date range, with Excel export."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from shr.ui.common import (
    date_range_picker,
    empty_state,
    get_services,
    indicator_label,
    page_header,
    require_role,
    review_notice,
    settings,
    show_table,
    style_fig,
)

user = require_role("viewer")
services = get_services()
cfg = settings()

page_header("Reports", "Attendance rates, review items and activity for a period, with an Excel export.")
c_period, c_dl = st.columns([3, 1], vertical_alignment="bottom")
with c_period:
    start, end = date_range_picker("Period", 30, key="reports")
c_dl.download_button("Download Excel report", services.reports.excel_report(start, end),
                     f"shr_report_{start}_{end}.xlsx",
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary",
                     icon=":material/download:", width="stretch")
st.caption(f"{start:%d %b %Y} – {end:%d %b %Y}")

att = services.reports.attendance_summary(start, end)
alerts = services.reports.alert_summary(start, end)
activity = services.reports.activity_summary(start, end)

tab_att, tab_rev, tab_act = st.tabs([":material/how_to_reg: Attendance", ":material/flag: Review items",
                                     ":material/directions_walk: Activity"])

with tab_att:
    if att.empty:
        empty_state("No attendance records in this period",
                    "Records appear once a session has been opened and closed.")
    else:
        threshold = st.slider("Highlight students below (%)", 50, 100, 80, step=5, key="rep_threshold")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Students", len(att), border=True, icon=":material/groups:")
        c2.metric("Average attendance", f"{att['attendance_rate_%'].mean():.1f}%", border=True,
                  icon=":material/percent:")
        c3.metric(f"Below {threshold}%", int((att["attendance_rate_%"] < threshold).sum()), border=True,
                  icon=":material/trending_down:")
        c4.metric("Sessions counted", int(att["sessions"].max()), border=True, icon=":material/event:")
        query = st.text_input("Search students", placeholder="Name or code", key="rep_search").strip().lower()
        shown = att
        if query:
            shown = att[(att["name"] + " " + att["student_code"]).str.lower().str.contains(query, regex=False)]
        if not cfg.processing.show_names:
            shown = shown.assign(name=shown["student_code"])
        with st.container(border=True):
            ranked = shown.sort_values("attendance_rate_%")
            fig = px.bar(ranked, x="attendance_rate_%", y="name", orientation="h", range_x=[0, 100],
                         color=ranked["attendance_rate_%"] >= threshold,
                         color_discrete_map={True: "#0d7a6f", False: "#f2a541"},
                         hover_data=["present", "late", "absent", "excused"])
            fig.add_vline(x=threshold, line_dash="dot", line_color="rgba(128,128,128,.7)",
                          annotation_text=f"{threshold}%", annotation_position="top")
            fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title="Attendance rate (%)")
            st.plotly_chart(style_fig(fig, height=max(280, 26 * len(ranked) + 100)), width="stretch")
        st.dataframe(shown, hide_index=True, column_config={
            "attendance_rate_%": st.column_config.ProgressColumn("Attendance", min_value=0, max_value=100,
                                                                 format="%.1f%%")})

with tab_rev:
    if alerts is None or alerts.empty:
        empty_state("No review items in this period", "Items appear when the Live view flags something to check.")
    else:
        review_notice()
        data = alerts.assign(indicator=alerts["alert_type"].map(indicator_label))
        r1, r2, r3 = st.columns(3)
        r1.metric("Review items", int(data["count"].sum()), border=True, icon=":material/flag:")
        r2.metric("Still pending", int(data.loc[data["status"] == "pending", "count"].sum()), border=True,
                  icon=":material/inbox:")
        r3.metric("Dismissed", int(data.loc[data["status"] == "dismissed", "count"].sum()), border=True,
                  icon=":material/close:")
        with st.container(border=True):
            by_type = data.groupby(["indicator", "status"])["count"].sum().reset_index()
            fig = px.bar(by_type, x="count", y="indicator", color="status", orientation="h",
                         color_discrete_map={"pending": "#f2a541", "dismissed": "#a9b8b5",
                                             "noted": "#3c6e91", "resolved": "#0d7a6f"})
            fig.update_layout(yaxis_title=None, xaxis_title="Items")
            st.plotly_chart(style_fig(fig, height=max(240, 50 * by_type["indicator"].nunique() + 100)),
                            width="stretch")
        show_table(data[["indicator", "priority", "status", "count"]], "")

with tab_act:
    if activity.empty:
        empty_state("No activity logged in this period",
                    "Activity is logged from the Live view once an activity model is trained.")
    else:
        left, right = st.columns([1, 1.4])
        with left, st.container(border=True):
            donut = px.pie(activity, names="activity", values="minutes", hole=0.6)
            donut.update_traces(textinfo="percent+label", hovertemplate="%{label}: %{value} min<extra></extra>")
            st.plotly_chart(style_fig(donut, height=300), width="stretch")
        with right:
            show_table(activity, "")
