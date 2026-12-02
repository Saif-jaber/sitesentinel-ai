"""Run new inference jobs and inspect the resulting video evidence."""

from __future__ import annotations

import shutil
from pathlib import Path

import altair as alt
import streamlit as st

from src.dashboard.catalog import STATUS_LABELS
from src.dashboard.config import PROFILES, get_profile
from src.dashboard.jobs import (
    ACTIVE_STATUSES,
    DuplicateJobError,
    JobManager,
    UploadValidationError,
    fingerprint_files,
    stage_uploads,
)
from src.dashboard.ui import (
    download_file,
    format_count,
    format_duration,
    format_percent,
    frames_for,
    scoped_run,
    video_select,
)
from src.video.types import VIDEO_EXTENSIONS

STATUS_COLORS = {
    "Compliant": "#45d483",
    "Potential Missing Helmet": "#ff9f5a",
    "Potential Missing Vest": "#f2c14e",
    "Potential Missing Both": "#ff6b6b",
    "Uncertain": "#91a0b8",
}


def job_manager() -> JobManager:
    if "dashboard_job_manager" not in st.session_state:
        st.session_state.dashboard_job_manager = JobManager()
    return st.session_state.dashboard_job_manager


def status_label(value: str) -> str:
    return STATUS_LABELS.get(value, str(value).replace("_", " ").title())


@st.fragment(run_every="2s")
def live_job(job_id: str) -> None:
    manager = job_manager()
    try:
        job = manager.get(job_id)
    except (KeyError, OSError):
        st.warning("The selected job manifest could not be read.")
        return
    status = str(job.get("status", "unknown"))
    st.markdown(f"**Status:** {status.title()}")
    st.progress(
        min(max(float(job.get("progress", 0.0)), 0.0), 1.0),
        text=(
            f"{job.get('current_video') or 'Preparing detectors'} · "
            f"{int(job.get('processed_frames', 0)):,} / "
            f"{int(job.get('source_frames', 0)):,} frames"
        ),
    )
    detail = st.columns(3)
    detail[0].metric("Videos", int(job.get("video_count", 0)))
    detail[1].metric(
        "Profile",
        get_profile(str(job.get("profile", "production"))).label,
    )
    detail[2].metric("Current video", job.get("current_video") or "—")
    if job.get("errors"):
        with st.expander("Job errors", expanded=True):
            for error in job["errors"]:
                st.error(
                    f"{Path(str(error.get('path', ''))).name or 'Job'}: "
                    f"{error.get('error', 'Unknown error')}"
                )
    if job.get("error") and not job.get("errors"):
        st.error(str(job["error"]))
    if status in {"completed", "partial", "failed", "interrupted"}:
        if job.get("result_run_id"):
            st.session_state.global_run_id = str(job["result_run_id"])
        st.cache_data.clear()
        st.rerun(scope="app")


manager = job_manager()
jobs = manager.list_jobs()
active = [job for job in jobs if job.get("status") in ACTIVE_STATUSES]
if st.session_state.get("active_job_id") not in {
    job["job_id"] for job in active
}:
    st.session_state.active_job_id = active[0]["job_id"] if active else ""

st.subheader("Analyze a new video")
st.caption(
    "Upload one or more videos. Inference runs in a single background worker "
    "so the dashboard remains usable while the selected profile processes frames."
)
form_column, status_column = st.columns([1.15, 1.0], gap="large")

with form_column:
    with st.form("new_inference_job", border=True):
        uploads = st.file_uploader(
            "Video files",
            type=[extension.lstrip(".") for extension in sorted(VIDEO_EXTENSIONS)],
            accept_multiple_files=True,
            help=(
                "Supported: MP4, MOV, AVI, MKV, and WebM. Uppercase extensions "
                "are accepted and normalized before processing."
            ),
        )
        profile_keys = list(PROFILES)
        profile_key = st.selectbox(
            "Analysis profile",
            options=profile_keys,
            format_func=lambda key: PROFILES[key].label,
            help="The production baseline is the validated Phase 8 configuration.",
        )
        profile = PROFILES[profile_key]
        st.caption(profile.description)
        if profile.experimental:
            st.warning(profile.caveat, icon=":material/science:")
        submitted = st.form_submit_button(
            "Start inference",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )
    if submitted:
        if not uploads:
            st.error("Choose at least one video file.")
        else:
            batch_dir: Path | None = None
            try:
                with st.spinner("Validating video uploads..."):
                    batch_dir, paths = stage_uploads(uploads)
                    fingerprint = fingerprint_files(paths, profile_key)
                    job_id = manager.submit(
                        paths,
                        profile_key,
                        fingerprint=fingerprint,
                    )
                st.session_state.active_job_id = job_id
                st.toast("Inference job queued.", icon=":material/check_circle:")
                st.rerun()
            except DuplicateJobError as exc:
                if batch_dir is not None:
                    shutil.rmtree(batch_dir, ignore_errors=True)
                st.warning(str(exc), icon=":material/content_copy:")
            except UploadValidationError as exc:
                st.error(str(exc), icon=":material/error:")
            except Exception as exc:
                if batch_dir is not None:
                    shutil.rmtree(batch_dir, ignore_errors=True)
                st.error(f"Could not start inference: {exc}")

with status_column:
    with st.container(border=True):
        st.subheader("Inference status")
        if st.session_state.get("active_job_id"):
            live_job(st.session_state.active_job_id)
        else:
            st.info(
                "No inference is running. This panel updates every two seconds "
                "while a job is active.",
                icon=":material/hourglass_empty:",
            )
            if jobs:
                latest = jobs[0]
                st.caption(
                    f"Most recent job: {latest.get('status', 'unknown').title()} · "
                    f"{latest.get('created_utc', '')[:16].replace('T', ' ')} UTC"
                )
        st.caption(
            "New jobs are written under outputs/dashboard/runs/. The latest "
            "completed run becomes the selected analysis scope automatically."
        )

st.divider()
st.subheader("Review an analyzed video")
run = scoped_run()
if run is None:
    st.info("Process a run first, or select a historical run in the sidebar.")
    st.stop()

video = video_select(run, key="video_monitoring_selection")
if video is None:
    st.info("This run has no videos.")
    st.stop()

frames = frames_for(video)
metrics = st.columns(4)
metrics[0].metric("Frames", format_count(video.processed_frames))
metrics[1].metric("Candidate tracks", format_count(video.track_count))
metrics[2].metric("Potential alerts", format_count(video.alert_count))
metrics[3].metric("Duration", format_duration(video.duration_seconds))
if frames.empty:
    st.warning("Frame-level results are unavailable for this video.")
else:
    last_time = float(frames["timestamp_seconds"].max())
    player, detail = st.columns([1.5, 1.0], gap="large")
    with player:
        selected_time = st.slider(
            "Playback position (seconds)",
            min_value=0.0,
            max_value=max(last_time, 1.0),
            value=min(1.0, last_time),
            step=0.5,
            help=(
                "The annotated and original videos start at this timestamp. "
                "It also selects the nearest frame for inspection."
            ),
        )
        options = []
        if video.annotated_path is not None:
            options.append("Annotated")
        if video.source_path is not None:
            options.append("Original")
        if not options:
            st.info("No playable artifact is available for this video.")
        else:
            source = st.segmented_control(
                "Playback source",
                options=options,
                default=options[0],
                label_visibility="collapsed",
                key=f"playback_source_{run.run_id}_{video.key}",
            )
            path = (
                video.annotated_path
                if source == "Annotated"
                else video.source_path
            )
            if path is not None:
                st.video(str(path), start_time=int(selected_time), format="video/mp4")
                st.caption(f"{source} · {path.name}")
            download_file(
                video.annotated_path,
                label="Download annotated MP4",
                mime="video/mp4",
                key=f"download_annotated_{run.run_id}_{video.key}",
            )

    with detail:
        nearest = frames.iloc[
            (frames["timestamp_seconds"] - selected_time).abs().argsort()[:1]
        ].iloc[0]
        st.markdown(
            f"**Frame {int(nearest['frame_index'])}** · "
            f"{float(nearest['timestamp_seconds']):.2f}s"
        )
        st.metric(
            "Overall status",
            status_label(str(nearest["frame_status"])),
            help=str(nearest.get("overall_reason", "")),
        )
        st.caption(
            f"Helmet: {status_label(str(nearest.get('helmet_status', '')))} · "
            f"Vest: {status_label(str(nearest.get('vest_status', '')))} · "
            f"Person confidence: "
            f"{format_percent(float(nearest.get('person_confidence', 0.0)))}"
        )
        same_time = frames[
            (frames["timestamp_seconds"] - nearest["timestamp_seconds"]).abs()
            < 1e-6
        ].copy()
        same_time["Track"] = same_time["track_id"].astype(str)
        same_time["Candidate"] = same_time["worker_id"].astype(str)
        same_time["Status"] = same_time["frame_status"].apply(status_label)
        same_time["Helmet"] = same_time["helmet_status"].apply(status_label)
        same_time["Vest"] = same_time["vest_status"].apply(status_label)
        st.dataframe(
            same_time[
                ["Track", "Candidate", "Status", "Helmet", "Vest", "alert_id"]
            ].rename(columns={"alert_id": "Alert"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Worker candidate IDs are tracking labels, not verified identities."
        )

    st.subheader("Status over time")
    timeline_source = frames.copy()
    timeline_source["Second"] = (
        timeline_source["timestamp_seconds"].round(0).astype(int)
    )
    timeline_source["Status"] = timeline_source["frame_status"].apply(
        status_label
    )
    timeline = (
        timeline_source.groupby(["Second", "Status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for label in STATUS_COLORS:
        if label not in timeline.columns:
            timeline[label] = 0
    melted = timeline.melt(
        id_vars="Second",
        value_vars=list(STATUS_COLORS),
        var_name="Status",
        value_name="Observations",
    )
    chart = (
        alt.Chart(melted)
        .mark_area(opacity=0.9, line=False)
        .encode(
            x=alt.X("Second:Q", title="Video time (seconds)"),
            y=alt.Y(
                "Observations:Q",
                title="Person-frame observations",
                stack="zero",
            ),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=list(STATUS_COLORS),
                    range=list(STATUS_COLORS.values()),
                ),
                legend=alt.Legend(orient="bottom", columns=3),
            ),
            tooltip=[
                alt.Tooltip("Second:Q", title="Second"),
                alt.Tooltip("Status:N"),
                alt.Tooltip("Observations:Q", format=","),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Stacked counts show how many tracked person-frames had each status. "
        "Uncertain means the evidence was insufficient, not non-compliant."
    )
