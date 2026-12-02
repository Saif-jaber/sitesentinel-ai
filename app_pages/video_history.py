"""Browse every processed run and its downloadable artifacts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.catalog import format_utc
from src.dashboard.ui import (
    cached_runs,
    download_file,
    format_count,
    format_duration,
    json_download,
    run_caption,
    run_label,
    show_source_or_annotated,
    video_select,
)

runs = cached_runs()
if not runs:
    st.warning("No processed runs were found.")
    st.stop()

run_frame = pd.DataFrame(
    [
        {
            "Run": run.label,
            "Profile": run.profile_label,
            "Kind": run.kind.title(),
            "Created (UTC)": format_utc(run.created_utc),
            "Videos": run.video_count,
            "Frames": run.processed_frames,
            "Candidate tracks": run.track_count,
            "Potential alerts": run.alert_count,
            "Experimental": "Yes" if run.experimental else "No",
        }
        for run in runs
    ]
)

with st.container(border=True):
    st.subheader("Processed runs")
    filters = st.columns([1.0, 1.0, 2.0])
    kinds = sorted(run_frame["Kind"].unique().tolist())
    selected_kinds = filters[0].multiselect(
        "Run type",
        options=kinds,
        default=kinds,
        key="history_kind_filter",
    )
    selected_experimental = filters[1].selectbox(
        "Configuration status",
        options=["All runs", "Production only", "Experimental only"],
        key="history_experimental_filter",
    )
    search = filters[2].text_input(
        "Search run name",
        placeholder="Filter by run label",
        key="history_search",
    )
    visible_runs = [
        run
        for run in runs
        if run.kind.title() in selected_kinds
        and (
            selected_experimental == "All runs"
            or (selected_experimental == "Experimental only")
            == run.experimental
        )
        and (
            not search.strip()
            or search.strip().lower() in run.label.lower()
        )
    ]
    visible_frame = run_frame[
        run_frame["Run"].isin([run.label for run in visible_runs])
    ]
    st.dataframe(
        visible_frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Frames": st.column_config.NumberColumn(format="%d"),
            "Videos": st.column_config.NumberColumn(format="%d"),
            "Candidate tracks": st.column_config.NumberColumn(format="%d"),
            "Potential alerts": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.caption(
        f"{len(visible_runs)} of {len(runs)} run(s) shown. "
        "New dashboard jobs appear after their summary file is written."
    )

if not visible_runs:
    st.info("No runs match the current filters.")
    st.stop()

default_run_id = st.session_state.get("global_run_id")
visible_ids = [run.run_id for run in visible_runs]
default_index = (
    visible_ids.index(default_run_id) if default_run_id in visible_ids else 0
)
selected_run_id = st.selectbox(
    "Inspect run",
    options=visible_ids,
    index=default_index,
    format_func=lambda run_id: run_label(
        next(run for run in visible_runs if run.run_id == run_id)
    ),
    key="history_run_selection",
)
run = next(item for item in visible_runs if item.run_id == selected_run_id)
st.caption(f"{run_caption(run)} · created {format_utc(run.created_utc)}")
if run.experimental:
    st.warning(
        run.caveat
        or "Experimental configuration. Results are not accuracy-validated.",
        icon=":material/science:",
    )

video = video_select(run, key="history_video_selection")
if video is None:
    st.info("This run has no video rows.")
    st.stop()

metrics = st.columns(5)
metrics[0].metric("Frames", format_count(video.processed_frames))
metrics[1].metric("Candidate tracks", format_count(video.track_count))
metrics[2].metric("Potential alerts", format_count(video.alert_count))
metrics[3].metric("Duration", format_duration(video.duration_seconds))
metrics[4].metric(
    "Source",
    "Available" if video.source_path is not None else "Missing",
)

player, downloads = st.columns([1.55, 1.0], gap="large")
with player:
    show_source_or_annotated(video)
with downloads:
    with st.container(border=True):
        st.subheader("Artifacts")
        download_file(
            run.root / "summary.csv",
            label="Run summary CSV",
            mime="text/csv",
            key=f"history_summary_{run.run_id}",
        )
        download_file(
            video.frames_csv,
            label="Frame observations CSV",
            mime="text/csv",
            key=f"history_frames_{run.run_id}_{video.key}",
        )
        download_file(
            video.alerts_csv,
            label="Alerts CSV",
            mime="text/csv",
            key=f"history_alerts_{run.run_id}_{video.key}",
        )
        download_file(
            video.tracks_csv,
            label="Tracks CSV",
            mime="text/csv",
            key=f"history_tracks_{run.run_id}_{video.key}",
        )
        download_file(
            video.detections_csv,
            label="Detections CSV",
            mime="text/csv",
            key=f"history_detections_{run.run_id}_{video.key}",
        )
        metadata_path = next(
            (
                path
                for path in (
                    run.root / "run_metadata.json",
                    run.root / "videos" / "run_metadata.json",
                    video.output_dir / "run_metadata.json",
                )
                if path.is_file()
            ),
            None,
        )
        json_download(
            metadata_path,
            label="Run metadata JSON",
            key=f"history_metadata_{run.run_id}",
        )
        if metadata_path is None:
            st.caption("No run_metadata.json was found for this run.")
        st.caption(
            "CSV files contain model, tracking, and temporal evidence. "
            "They do not contain verified identities."
        )

left, right = st.columns([1.0, 1.0], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Video details")
        st.write(
            {
                "Video": video.name,
                "Output directory": str(video.output_dir),
                "Source path": str(video.source_path)
                if video.source_path is not None
                else "Not available",
                "Annotated video": str(video.annotated_path)
                if video.annotated_path is not None
                else "Not available",
            }
        )
        summary = {
            key: value
            for key, value in video.summary.items()
            if value not in (None, "")
        }
        with st.expander("Video summary row"):
            st.json(summary)

with right:
    with st.container(border=True):
        st.subheader("Run configuration")
        if run.configuration:
            st.json(run.configuration)
        else:
            st.caption("No configuration metadata was recorded for this run.")
        st.caption(
            "Production baseline uses the Phase 8 configuration. Experimental "
            "profiles are marked in the run list and must not be presented as "
            "validated accuracy."
        )

st.info(
    "Annotated videos are generated artifacts. If a source or artifact path "
    "was moved after processing, the player and download controls may be "
    "unavailable while CSV summaries remain readable.",
    icon=":material/folder_open:",
)
