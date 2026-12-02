"""Shared presentation helpers for the SiteSentinel dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard.catalog import (
    RunRecord,
    VideoRecord,
    discover_runs,
    load_frames,
    load_run_alerts,
    load_run_frames,
    status_counts,
)
from src.dashboard.config import PROFILES
from src.dashboard.reviews import apply_reviews, load_reviews
from src.violation import OVERALL_STATUSES


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, remainder = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {remainder:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def format_count(value: float, noun: str = "") -> str:
    number = f"{int(value):,}"
    return f"{number} {noun}".strip()


def format_percent(value: float, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def run_label(run: RunRecord) -> str:
    suffix = " · experimental" if run.experimental else ""
    return f"{run.label}{suffix}"


def run_caption(run: RunRecord) -> str:
    profile = PROFILES.get(run.profile)
    profile_label = profile.label if profile else run.profile_label
    return (
        f"{profile_label} · {run.processed_frames:,} frames · "
        f"{run.video_count} video{'s' if run.video_count != 1 else ''}"
    )


def sidebar_scope(runs: list[RunRecord]) -> RunRecord | None:
    st.sidebar.markdown("#### Analysis scope")
    if not runs:
        st.sidebar.warning("No processed runs were found.")
        return None
    ids = [run.run_id for run in runs]
    current = st.session_state.get("global_run_id")
    if current not in ids:
        current = ids[0]
        st.session_state.global_run_id = current
    selected = st.sidebar.selectbox(
        "Processed run",
        options=ids,
        index=ids.index(current),
        format_func=lambda run_id: run_label(
            next(run for run in runs if run.run_id == run_id)
        ),
        key="global_run_id",
        help=(
            "Choose the processed run used by Overview, Monitoring, Alerts, "
            "and Analytics. Video history always lists every run."
        ),
    )
    run = next(run for run in runs if run.run_id == selected)
    st.sidebar.caption(run_caption(run))
    if run.experimental:
        st.sidebar.warning(
            run.caveat or "Experimental configuration. Not validated for accuracy.",
            icon=":material/science:",
        )
    if st.sidebar.button(
        "Refresh processed data",
        icon=":material/refresh:",
        width="stretch",
    ):
        st.cache_data.clear()
        st.rerun()
    return run


def scoped_run() -> RunRecord | None:
    runs = cached_runs()
    run_id = st.session_state.get("global_run_id")
    for run in runs:
        if run.run_id == run_id:
            return run
    return runs[0] if runs else None


@st.cache_data(ttl=20, show_spinner=False)
def cached_runs() -> list[RunRecord]:
    return discover_runs()


@st.cache_data(show_spinner=False)
def cached_frames(path: str) -> pd.DataFrame:
    video = VideoRecord(
        key=Path(path).parent.name,
        name=Path(path).name,
        run_id="",
        output_dir=Path(path).parent,
        source_path=None,
        annotated_path=None,
        frames_csv=Path(path),
        alerts_csv=None,
        tracks_csv=None,
        detections_csv=None,
    )
    return load_frames(video)


def frames_for(video: VideoRecord) -> pd.DataFrame:
    if video.frames_csv is None:
        return pd.DataFrame()
    return cached_frames(str(video.frames_csv))


def runs_alerts(run: RunRecord) -> pd.DataFrame:
    alerts = load_run_alerts(run)
    return apply_reviews(alerts, load_reviews())


def run_frames(run: RunRecord) -> pd.DataFrame:
    return load_run_frames(run)


def status_count_frame(frames: pd.DataFrame) -> pd.DataFrame:
    counts = status_counts(frames)
    return pd.DataFrame(
        {
            "status": [status.replace("_", " ").title() for status in OVERALL_STATUSES],
            "observations": [counts[status] for status in OVERALL_STATUSES],
        }
    )


def video_select(
    run: RunRecord,
    *,
    key: str,
    label: str = "Video",
) -> VideoRecord | None:
    if not run.videos:
        return None
    names = [video.name for video in run.videos]
    selected = st.selectbox(
        label,
        options=names,
        key=key,
        help="Choose one processed video. Track and worker IDs are candidates.",
    )
    return next(video for video in run.videos if video.name == selected)


def alert_table_frame(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame()
    table = alerts.copy()
    table["Potential type"] = (
        table["potential_types"].astype(str).str.replace("_", " ").str.title()
    )
    table["Start"] = table["start_time_seconds"].apply(format_duration)
    table["End"] = table["end_time_seconds"].apply(
        lambda value: format_duration(value) if value > 0 else "Active"
    )
    table["Review"] = table["review_decision"].str.title()
    table["Identity"] = "Not verified"
    table["End reason"] = table["end_reason"].astype(str).str.replace(
        "_", " "
    ).str.title()
    columns = [
        "alert_id",
        "video_name",
        "track_id",
        "Potential type",
        "Start",
        "End",
        "observations",
        "potential_observations",
        "Review",
        "End reason",
        "Identity",
    ]
    table = table[columns].rename(
        columns={
            "alert_id": "Alert",
            "video_name": "Video",
            "track_id": "Track",
            "observations": "Observations",
            "potential_observations": "Potential",
        }
    )
    return table


def download_file(
    path: Path | None,
    *,
    label: str,
    mime: str,
    key: str,
) -> None:
    if path is None or not path.is_file():
        return
    st.download_button(
        label,
        data=path.read_bytes(),
        file_name=path.name,
        mime=mime,
        icon=":material/download:",
        key=key,
        width="stretch",
    )


def json_download(path: Path | None, *, label: str, key: str) -> None:
    if path is None or not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        data = json.dumps(payload, indent=2)
    except (OSError, json.JSONDecodeError):
        return
    st.download_button(
        label,
        data=data,
        file_name=path.name,
        mime="application/json",
        icon=":material/data_object:",
        key=key,
        width="stretch",
    )


def show_source_or_annotated(video: VideoRecord) -> None:
    options = []
    if video.annotated_path is not None:
        options.append("Annotated")
    if video.source_path is not None:
        options.append("Original")
    if not options:
        st.info("No playable video artifact is available for this selection.")
        return
    selected = st.segmented_control(
        "Video source",
        options=options,
        default=options[0],
        key=f"video_source_{video.run_id}_{video.key}",
        label_visibility="collapsed",
    )
    path = (
        video.annotated_path
        if selected == "Annotated"
        else video.source_path
    )
    if path is None:
        return
    st.video(str(path), format="video/mp4")
    st.caption(f"{selected} · {path.name}")
