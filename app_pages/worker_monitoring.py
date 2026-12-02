"""Inspect candidate tracks and their temporal safety evidence."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.catalog import STATUS_LABELS
from src.dashboard.ui import (
    format_count,
    format_duration,
    format_percent,
    frames_for,
    scoped_run,
    video_select,
)
from src.violation import (
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
)

STATUS_COLORS = {
    "Compliant": "#45d483",
    "Potential Missing Helmet": "#ff9f5a",
    "Potential Missing Vest": "#f2c14e",
    "Potential Missing Both": "#ff6b6b",
    "Uncertain": "#91a0b8",
}
POTENTIAL_STATUSES = {
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_MISSING_BOTH,
}


def status_label(value: str) -> str:
    return STATUS_LABELS.get(value, str(value).replace("_", " ").title())


run = scoped_run()
if run is None:
    st.warning("No processed video results were found.")
    st.stop()
video = video_select(run, key="worker_monitoring_video")
if video is None:
    st.info("This run has no videos.")
    st.stop()

st.caption(
    "Track and worker IDs are candidate labels from tracking and association. "
    "They do not verify a person's identity and can fragment, merge, or transfer "
    "between people, especially across cameras or occlusions."
)
frames = frames_for(video)
if frames.empty:
    st.info("No frame-level observations are available for this video.")
    st.stop()

tracked = frames[frames["track_id"].astype(str).str.strip() != ""].copy()
if tracked.empty:
    st.info("No tracked person observations are available for this video.")
    st.stop()

tracked["track"] = tracked["track_id"].astype(str)
tracked["status_label"] = tracked["frame_status"].apply(status_label)
workers = []
for track, group in tracked.groupby("track", sort=True):
    statuses = group["frame_status"]
    workers.append(
        {
            "track": track,
            "candidate": ", ".join(
                sorted(
                    {
                        str(value)
                        for value in group["worker_id"].tolist()
                        if str(value).strip()
                    }
                )
            )
            or "—",
            "observations": len(group),
            "first_seen": float(group["timestamp_seconds"].min()),
            "last_seen": float(group["timestamp_seconds"].max()),
            "compliant": int((statuses == "COMPLIANT").sum()),
            "potential": int(statuses.isin(POTENTIAL_STATUSES).sum()),
            "uncertain": int((statuses == "UNCERTAIN").sum()),
            "alerts": int(
                group.loc[
                    group["alert_id"].astype(str).str.strip() != "", "alert_id"
                ].nunique()
            ),
            "last_status": status_label(str(statuses.iloc[-1])),
        }
    )
worker_table = pd.DataFrame(workers).sort_values(
    ["alerts", "potential", "observations"],
    ascending=False,
    ignore_index=True,
)

left, right = st.columns([1.0, 1.45], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Candidate tracks")
        st.dataframe(
            worker_table.rename(
                columns={
                    "track": "Track",
                    "candidate": "Candidate ID",
                    "observations": "Frames",
                    "first_seen": "First (s)",
                    "last_seen": "Last (s)",
                    "compliant": "Compliant",
                    "potential": "Potential",
                    "uncertain": "Uncertain",
                    "alerts": "Alerts",
                    "last_status": "Last status",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "First (s)": st.column_config.NumberColumn(format="%.1f"),
                "Last (s)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption(
            f"{len(worker_table)} candidate track(s) in {video.name}. "
            "A single person can appear as more than one candidate."
        )

with right:
    selected = st.selectbox(
        "Inspect candidate track",
        options=worker_table["track"].tolist(),
        format_func=lambda track: (
            f"Track {track} · "
            f"{worker_table.loc[worker_table['track'] == track, 'candidate'].iloc[0]}"
        ),
        key="worker_track_selection",
    )
    track_frames = tracked[tracked["track"] == selected].sort_values(
        "timestamp_seconds"
    )
    potential_frames = track_frames[
        track_frames["frame_status"].isin(POTENTIAL_STATUSES)
    ]
    alert_count = int(
        track_frames.loc[
            track_frames["alert_id"].astype(str).str.strip() != "", "alert_id"
        ].nunique()
    )
    metrics = st.columns(4)
    metrics[0].metric("Observations", format_count(len(track_frames)))
    metrics[1].metric(
        "Time in view",
        format_duration(
            float(track_frames["timestamp_seconds"].max())
            - float(track_frames["timestamp_seconds"].min())
        ),
    )
    metrics[2].metric("Potential frames", format_count(len(potential_frames)))
    metrics[3].metric("Potential alerts", format_count(alert_count))
    st.caption(
        f"Last observed status: **{status_label(str(track_frames['frame_status'].iloc[-1]))}** · "
        f"Potential person-frames: "
        f"{format_percent(len(potential_frames) / len(track_frames))}"
    )
    if alert_count:
        alert_ids = sorted(
            {
                str(value)
                for value in track_frames["alert_id"].tolist()
                if str(value).strip()
            }
        )
        st.warning(
            "Linked potential alerts: " + ", ".join(alert_ids),
            icon=":material/crisis_alert:",
        )
    else:
        st.success(
            "No temporal potential alert is linked to this candidate.",
            icon=":material/check_circle:",
        )

    threshold = 0.60
    try:
        threshold = float(
            run.configuration.get("temporal", {}).get(
                "min_potential_ratio", threshold
            )
        )
    except (TypeError, ValueError):
        pass
    base = alt.Chart(track_frames).encode(
        x=alt.X("timestamp_seconds:Q", title="Video time (seconds)"),
        y=alt.Y(
            "potential_ratio:Q",
            title="Potential ratio in rolling window",
            scale=alt.Scale(domain=[0, 1]),
        ),
    )
    line = base.mark_line(color="#3b4a61", strokeWidth=1.5)
    points = base.mark_circle(size=70, opacity=0.85).encode(
        color=alt.Color(
            "status_label:N",
            title="Frame status",
            scale=alt.Scale(
                domain=list(STATUS_COLORS),
                range=list(STATUS_COLORS.values()),
            ),
        ),
        tooltip=[
            alt.Tooltip("timestamp_seconds:Q", title="Second", format=".2f"),
            alt.Tooltip("status_label:N", title="Status"),
            alt.Tooltip("potential_ratio:Q", title="Potential ratio", format=".3f"),
            alt.Tooltip("window_observations:Q", title="Window observations"),
            alt.Tooltip("alert_id:N", title="Alert"),
        ],
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="#ff6b6b", strokeDash=[5, 4])
        .encode(y="threshold:Q")
    )
    st.altair_chart(
        (line + points + rule).properties(height=300),
        width="stretch",
    )
    st.caption(
        f"Potential ratio is the share of recent window observations in a "
        f"potential PPE state. The dashed line marks the configured "
        f"{threshold:.2f} persistence threshold."
    )

    with st.container(border=True):
        st.subheader("Observation detail")
        only_flagged = st.toggle(
            "Only potential or alert-linked frames",
            value=bool(len(potential_frames) or alert_count),
            key="worker_only_flagged",
        )
        detail = potential_frames if only_flagged else track_frames
        detail = detail.copy()
        total_detail = len(detail)
        detail = detail.head(1000)
        detail["Time"] = detail["timestamp_seconds"].apply(
            lambda value: f"{float(value):.2f}s"
        )
        detail["Status"] = detail["frame_status"].apply(status_label)
        detail["Helmet"] = detail["helmet_status"].apply(status_label)
        detail["Vest"] = detail["vest_status"].apply(status_label)
        detail["Temporal"] = (
            detail["temporal_status"].astype(str).str.replace("_", " ").str.title()
        )
        columns = [
            "Time",
            "Status",
            "Helmet",
            "Vest",
            "Temporal",
            "potential_ratio",
            "alert_id",
        ]
        st.dataframe(
            detail[columns].rename(
                columns={
                    "potential_ratio": "Potential ratio",
                    "alert_id": "Alert",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Potential ratio": st.column_config.NumberColumn(format="%.3f")
            },
        )
        if total_detail > 1000:
            st.caption(
                f"Showing 1,000 of {total_detail:,} rows. Use the video "
                "monitoring timeline for full-run context."
            )
