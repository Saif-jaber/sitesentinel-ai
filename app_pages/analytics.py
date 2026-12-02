"""Descriptive analytics for the selected processing run."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.catalog import STATUS_LABELS, alerts_by_type
from src.dashboard.reviews import review_counts
from src.dashboard.ui import (
    format_count,
    format_duration,
    format_percent,
    run_frames,
    runs_alerts,
    scoped_run,
)
from src.violation import (
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
)

POTENTIAL_STATUSES = {
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_MISSING_BOTH,
}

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
DECISION_LABELS = {
    "supported": "Supported",
    "unsupported": "Unsupported",
    "unlabelable": "Unlabelable",
    "unreviewed": "Unreviewed",
}
TEMPORAL_LABELS = {
    "COMPLIANT": "Compliant",
    "FRAME_LEVEL_POTENTIAL": "Frame-level potential",
    "TEMPORALLY_PERSISTENT_POTENTIAL": "Persistent potential",
    "NO_CURRENT_POTENTIAL": "No current potential",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
}


def status_label(value: str) -> str:
    return STATUS_LABELS.get(value, str(value).replace("_", " ").title())


run = scoped_run()
if run is None:
    st.warning("No processed video results were found.")
    st.stop()
frames = run_frames(run)
alerts = runs_alerts(run)
st.caption(
    "Descriptive operational analytics for the selected run. These charts "
    "summarize model and tracking output; they are not accuracy measurements."
)

if frames.empty:
    st.info("No frame-level observations are available for this run.")
    st.stop()

observed_people = len(frames)
potential_people = int(frames["frame_status"].isin(POTENTIAL_STATUSES).sum())
average_confidence = float(frames["person_confidence"].mean())
alerts_per_thousand = (
    len(alerts) / observed_people * 1000 if observed_people else 0.0
)
alert_durations = (
    (alerts["end_time_seconds"] - alerts["start_time_seconds"]).clip(lower=0)
    if not alerts.empty
    else pd.Series(dtype=float)
)
mean_duration = float(alert_durations.mean()) if len(alert_durations) else 0.0

metrics = st.columns(5)
metrics[0].metric(
    "Person observations",
    format_count(observed_people),
    help="Rows across all tracked person-frames in this run.",
)
metrics[1].metric(
    "Potential rate",
    format_percent(
        potential_people / observed_people if observed_people else 0.0
    ),
    help="Share of person-frame observations with an instantaneous potential state.",
)
metrics[2].metric(
    "Alerts / 1k observations",
    f"{alerts_per_thousand:.1f}",
    help="Temporal potential alerts normalized by person-frame observations.",
)
metrics[3].metric(
    "Mean alert duration",
    format_duration(mean_duration),
    help="Average recorded alert end minus start. Active alerts may be open.",
)
metrics[4].metric(
    "Mean person confidence",
    format_percent(average_confidence),
    help="Mean detector confidence for tracked person observations.",
)

left, right = st.columns([1.45, 1.0], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Status composition by video")
        composition = (
            frames.assign(Status=frames["frame_status"].apply(status_label))
            .groupby(["video", "Status"], as_index=False)
            .size()
            .rename(columns={"size": "Observations"})
        )
        chart = (
            alt.Chart(composition)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Observations:Q",
                    stack="normalize",
                    title="Share of person-frame observations",
                    axis=alt.Axis(format="%"),
                ),
                y=alt.Y("video:N", title=None, sort="-x"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=list(STATUS_COLORS),
                        range=list(STATUS_COLORS.values()),
                    ),
                    legend=alt.Legend(orient="bottom", columns=3),
                ),
                tooltip=[
                    alt.Tooltip("video:N", title="Video"),
                    alt.Tooltip("Status:N"),
                    alt.Tooltip("Observations:Q", format=","),
                ],
            )
            .properties(height=max(180, 64 * composition["video"].nunique()))
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Normalized bars compare status composition across videos with "
            "different durations and person counts."
        )

with right:
    with st.container(border=True):
        st.subheader("Temporal evidence state")
        temporal = (
            frames.assign(
                State=(
                    frames["temporal_status"]
                    .astype(str)
                    .map(TEMPORAL_LABELS)
                    .fillna(
                        frames["temporal_status"]
                        .astype(str)
                        .str.replace("_", " ")
                        .str.title()
                    )
                )
            )
            .groupby("State", as_index=False)
            .size()
            .rename(columns={"size": "Observations"})
            .sort_values("Observations", ascending=False)
        )
        temporal_chart = (
            alt.Chart(temporal)
            .mark_bar(color="#62a8ff", cornerRadiusTopRight=5)
            .encode(
                y=alt.Y(
                    "State:N",
                    title=None,
                    sort="-x",
                    axis=alt.Axis(labelLimit=210),
                ),
                x=alt.X("Observations:Q", title="Person-frames"),
                tooltip=[
                    alt.Tooltip("State:N"),
                    alt.Tooltip("Observations:Q", format=","),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(temporal_chart, width="stretch")
        st.caption(
            "INSUFFICIENT EVIDENCE is expected during occlusions and does not "
            "mean compliant or non-compliant."
        )

left, right = st.columns([1.0, 1.0], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Potential alert types")
        types = alerts_by_type(alerts)
        if types.empty:
            st.info("No temporal alerts in this run.")
        else:
            types["Type"] = (
                types["potential_type"]
                .apply(status_label)
                .str.replace("Potential ", "", regex=False)
            )
            chart = (
                alt.Chart(types)
                .mark_bar(color="#ff6b6b", cornerRadiusTopRight=5)
                .encode(
                    y=alt.Y(
                        "Type:N",
                        title=None,
                        sort="-x",
                        axis=alt.Axis(labelLimit=180),
                    ),
                    x=alt.X("alerts:Q", title="Alerts"),
                    tooltip=[
                        alt.Tooltip("Type:N"),
                        alt.Tooltip("alerts:Q", title="Alerts"),
                    ],
                )
                .properties(height=230)
            )
            st.altair_chart(chart, width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Alert review state")
        if alerts.empty:
            st.info("No temporal alerts in this run.")
        else:
            counts = review_counts(alerts)
            review_frame = pd.DataFrame(
                {
                    "Review": [
                        DECISION_LABELS[key] for key in DECISION_LABELS
                    ],
                    "Alerts": [counts[key] for key in DECISION_LABELS],
                }
            )
            chart = (
                alt.Chart(review_frame)
                .mark_bar(cornerRadiusTopRight=5)
                .encode(
                    y=alt.Y(
                        "Review:N",
                        title=None,
                        sort=list(REVIEW_COLORS),
                    ),
                    x=alt.X("Alerts:Q"),
                    color=alt.Color(
                        "Review:N",
                        scale=alt.Scale(
                            domain=list(REVIEW_COLORS),
                            range=list(REVIEW_COLORS.values()),
                        ),
                        legend=None,
                    ),
                    tooltip=["Review:N", alt.Tooltip("Alerts:Q")],
                )
                .properties(height=230)
            )
            st.altair_chart(chart, width="stretch")
            st.caption(
                "Human decisions are separate from the model's POTENTIAL alert "
                "state. Supported is not an accuracy label."
            )

left, right = st.columns([1.2, 1.0], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Alert duration distribution")
        if alerts.empty:
            st.info("No temporal alerts in this run.")
        else:
            durations = pd.DataFrame(
                {"Seconds": alert_durations[alert_durations > 0]}
            )
            if durations.empty:
                st.caption("All recorded alerts have zero or unknown duration.")
            else:
                histogram = (
                    alt.Chart(durations)
                    .mark_bar(color="#ff9f5a")
                    .encode(
                        x=alt.X(
                            "Seconds:Q",
                            bin=alt.Bin(maxbins=14),
                            title="Alert duration (seconds)",
                        ),
                        y=alt.Y("count():Q", title="Alerts"),
                        tooltip=[alt.Tooltip("count():Q", title="Alerts")],
                    )
                    .properties(height=230)
                )
                st.altair_chart(histogram, width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Most observed candidate tracks")
        top_tracks = (
            frames[frames["track_id"].astype(str).str.strip() != ""]
            .assign(
                Candidate=lambda data: (
                    data["track_id"].astype(str)
                    + " · "
                    + data["video"].astype(str)
                )
            )
            .groupby("Candidate", as_index=False)
            .agg(
                Observations=("frame_index", "size"),
                Potential=(
                    "frame_status",
                    lambda values: int(values.isin(POTENTIAL_STATUSES).sum()),
                ),
                Alerts=(
                    "alert_id",
                    lambda values: len(
                        {
                            str(value)
                            for value in values
                            if str(value).strip()
                        }
                    ),
                ),
            )
            .sort_values(
                ["Alerts", "Potential", "Observations"], ascending=False
            )
            .head(10)
        )
        st.dataframe(
            top_tracks,
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Candidate tracks can fragment or transfer between people. "
            "This table is descriptive, not a worker ranking."
        )

st.info(
    "No attached human ground truth means detection quality cannot be inferred "
    "from these charts. For label-based metrics, run the existing evaluation "
    "scripts against a labelled dataset separately.",
    icon=":material/science:",
)
