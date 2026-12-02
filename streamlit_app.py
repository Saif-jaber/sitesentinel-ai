"""SiteSentinel AI worker-safety review dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.dashboard.ui import cached_runs, sidebar_scope

st.set_page_config(
    page_title="SiteSentinel AI",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.markdown("## SiteSentinel AI")
st.sidebar.caption("Construction PPE review console")

pages = {
    "Monitor": [
        st.Page(
            "app_pages/overview.py",
            url_path="overview",
            title="Overview",
            icon=":material/space_dashboard:",
            help=(
                "Operational snapshot of the selected run: video and frame "
                "coverage, alert volume, review state, and known limitations."
            ),
        ),
        st.Page(
            "app_pages/video_monitoring.py",
            url_path="video-monitoring",
            title="Video monitoring",
            icon=":material/videocam:",
            help=(
                "Analyze new videos in the background, watch annotated or "
                "original footage, and inspect frame-level safety status."
            ),
        ),
        st.Page(
            "app_pages/worker_monitoring.py",
            url_path="worker-monitoring",
            title="Worker monitoring",
            icon=":material/engineering:",
            help=(
                "Review candidate tracks and worker observations without "
                "claiming identity verification. Inspect status timelines."
            ),
        ),
        st.Page(
            "app_pages/alerts.py",
            url_path="alerts",
            title="Alerts",
            icon=":material/crisis_alert:",
            help=(
                "Filter potential alerts, inspect their evidence, and record "
                "human-supported, unsupported, or unlabelable decisions."
            ),
        ),
    ],
    "Analyze": [
        st.Page(
            "app_pages/analytics.py",
            url_path="analytics",
            title="Analytics",
            icon=":material/monitoring:",
            help=(
                "Descriptive analytics for the selected run only: status mix, "
                "alert types, per-video comparisons, and detection counts."
            ),
        ),
        st.Page(
            "app_pages/video_history.py",
            url_path="video-history",
            title="Video history",
            icon=":material/history:",
            help=(
                "Browse every processed run and video, watch artifacts, and "
                "download summary, alert, track, and configuration files."
            ),
        ),
    ],
}

page = st.navigation(pages, position="sidebar")
runs = cached_runs()
sidebar_scope(runs)
st.title(page.title)
page.run()
