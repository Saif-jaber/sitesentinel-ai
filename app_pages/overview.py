"""Operational snapshot of the selected processing run."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.catalog import (
    STATUS_LABELS,
    alerts_by_type,
    format_utc,
)
from src.dashboard.reviews import review_counts
from src.dashboard.ui import (
    alert_table_frame,
    format_count,
    format_duration,
    format_percent,
    run_caption,
    run_frames,
    runs_alerts,
    scoped_run,
    status_count_frame,
)

STATUS_COLORS = {
    "Compliant": "#45d483",
    "Potential Missing Helmet": "#ff9f5a",
    "Potential Missing Vest": "#f2c14e",
    "Potential Missing Both": "#ff6b6b",
    "Uncertain": "#91a0b8",
}
REVIEW_COLORS = {
    "Supported": "#45d483",
    "Unsupported": "#ff6b6b",
    "Unlabelable": "#f2c14e",
    "Unreviewed": "#91a0b8",
}

run = scoped_run()
if run is None:
    st.warning("No processed video results were found.")
    st.stop()

st.caption(
    f"{run_caption(run)} · created {format_utc(run.created_utc)}"
)
if run.experimental:
    st.warning(
        run.caveat
        or "Experimental configuration. Results are not accuracy-validated.",
        icon=":material/science:",
    )

frames = run_frames(run)
alerts = runs_alerts(run)
counts = review_counts(alerts)
total_alerts = int(len(alerts))
reviewed = total_alerts - counts["unreviewed"]
coverage = reviewed / total_alerts if total_alerts else 0.0

metric_columns = st.columns(5)
metric_columns[0].metric(
    "Processed videos",
    format_count(run.video_count),
    help="Videos with a summary row in this run.",
)
metric_columns[1].metric(
    "Processed frames",
    format_count(run.processed_frames),
    help="Frames that completed detection, association, and status logic.",
)
metric_columns[2].metric(
    "Candidate tracks",
    format_count(run.track_count),
    help=(
        "Tracking IDs, not verified worker identities. The same person may "
        "receive more than one ID or appear in more than one video."
    ),
)
metric_columns[3].metric(
    "Potential alerts",
    format_count(total_alerts),
    help="Temporal events based on persistent potential PPE evidence.",
)
metric_columns[4].metric(
    "Human reviewed",
    format_percent(coverage),
    help="Share of potential alerts with a saved human review decision.",
)

left, right = st.columns([1.45, 1.0], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Frame status mix")
        status_frame = status_count_frame(frames)
        total_observations = int(status_frame["observations"].sum())
        if total_observations:
            chart = (
                alt.Chart(status_frame)
                .mark_bar(cornerRadiusTopRight=5)
                .encode(
                    y=alt.Y(
                        "status:N",
                        title=None,
                        sort=list(STATUS_COLORS),
                        axis=alt.Axis(labelLimit=210),
                    ),
                    x=alt.X(
                        "observations:Q",
                        title="Person-frame observations",
                    ),
                    color=alt.Color(
                        "status:N",
                        scale=alt.Scale(
                            domain=list(STATUS_COLORS),
                            range=list(STATUS_COLORS.values()),
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("status:N", title="Status"),
                        alt.Tooltip(
                            "observations:Q",
                            title="Observations",
                            format=",",
                        ),
                    ],
                )
                .properties(height=290)
            )
            st.altair_chart(chart, width="stretch")
            compliant = int(
                status_frame.loc[
                    status_frame["status"] == "Compliant", "observations"
                ].sum()
            )
            st.caption(
                f"{format_count(total_observations)} person-frame observations · "
                f"{format_percent(compliant / total_observations)} compliant."
            )
        else:
            st.info("No frame-level observations are available.")

with right:
    with st.container(border=True):
        st.subheader("Alert review queue")
        if total_alerts:
            st.progress(
                coverage,
                text=f"{reviewed} of {total_alerts} alerts reviewed",
            )
            queue = pd.DataFrame(
                {
                    "Review state": [
                        "Supported",
                        "Unsupported",
                        "Unlabelable",
                        "Unreviewed",
                    ],
                    "Alerts": [
                        counts["supported"],
                        counts["unsupported"],
                        counts["unlabelable"],
                        counts["unreviewed"],
                    ],
                }
            )
            queue_chart = (
                alt.Chart(queue)
                .mark_bar(cornerRadiusTopRight=5)
                .encode(
                    y=alt.Y(
                        "Review state:N",
                        title=None,
                        sort=list(REVIEW_COLORS),
                    ),
                    x=alt.X("Alerts:Q"),
                    color=alt.Color(
                        "Review state:N",
                        scale=alt.Scale(
                            domain=list(REVIEW_COLORS),
                            range=list(REVIEW_COLORS.values()),
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Review state:N"),
                        alt.Tooltip("Alerts:Q"),
                    ],
                )
                .properties(height=190)
            )
            st.altair_chart(queue_chart, width="stretch")
            st.caption(
                "Supported means a human found the evidence consistent with a "
                "potential PPE issue. It is not a ground-truth accuracy score."
            )
        else:
            st.info("This run has no temporal potential alerts.")
        st.metric(
            "Potential person-frames",
            format_count(run.potential_observations),
            help=(
                "Person-frame observations whose instantaneous PPE state was "
                "potentially non-compliant."
            ),
        )

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.subheader("Potential alert types")
        type_counts = alerts_by_type(alerts)
        if not type_counts.empty:
            type_counts["label"] = (
                type_counts["potential_type"]
                .map(STATUS_LABELS)
                .fillna(
                    type_counts["potential_type"]
                    .str.replace("_", " ")
                    .str.title()
                )
                .str.replace("Potential ", "", regex=False)
            )
            chart = (
                alt.Chart(type_counts)
                .mark_bar(color="#ff6b6b", cornerRadiusTopRight=5)
                .encode(
                    y=alt.Y(
                        "label:N",
                        title=None,
                        sort="-x",
                        axis=alt.Axis(labelLimit=180),
                    ),
                    x=alt.X("alerts:Q", title="Alerts"),
                    tooltip=[
                        alt.Tooltip("label:N", title="Type"),
                        alt.Tooltip("alerts:Q", title="Alerts"),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.caption("No potential alert types to summarize.")
        st.caption(
            f"Coverage: {format_duration(run.duration_seconds)} of processed "
            f"video across {run.video_count} file(s)."
        )

with right:
    with st.container(border=True):
        st.subheader("Recent potential alerts")
        if alerts.empty:
            st.info("No alerts are available for this run.")
        else:
            recent = alerts.sort_values(
                ["start_time_seconds", "video_name"],
                ascending=[False, True],
            ).head(5)
            st.dataframe(
                alert_table_frame(recent),
                hide_index=True,
                width="stretch",
                column_order=[
                    "Alert",
                    "Video",
                    "Track",
                    "Potential type",
                    "Start",
                    "Review",
                ],
                column_config={
                    "Alert": st.column_config.TextColumn(width="small"),
                    "Video": st.column_config.TextColumn(width="medium"),
                    "Track": st.column_config.TextColumn(width="small"),
                    "Potential type": st.column_config.TextColumn(
                        width="large"
                    ),
                    "Start": st.column_config.TextColumn(width="small"),
                    "Review": st.column_config.TextColumn(width="small"),
                },
            )

st.info(
    "Candidate track and worker IDs are not identity verification. "
    "Potential alerts are decision support, not confirmed violations. "
    "No human-labelled test set is attached, so this dashboard reports "
    "operational counts rather than accuracy.",
    icon=":material/info:",
)
