"""Filter potential alerts, inspect evidence, and save human reviews."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.catalog import STATUS_LABELS
from src.dashboard.reviews import (
    DECISIONS,
    review_counts,
    save_decision,
)
from src.dashboard.ui import (
    alert_table_frame,
    format_count,
    format_duration,
    format_percent,
    frames_for,
    runs_alerts,
    scoped_run,
)

STATUS_COLORS = {
    "Compliant": "#45d483",
    "Potential Missing Helmet": "#ff9f5a",
    "Potential Missing Vest": "#f2c14e",
    "Potential Missing Both": "#ff6b6b",
    "Uncertain": "#91a0b8",
}
DECISION_LABELS = {
    "unreviewed": "Unreviewed",
    "supported": "Supported",
    "unsupported": "Unsupported",
    "unlabelable": "Unlabelable",
}


def status_label(value: str) -> str:
    return STATUS_LABELS.get(value, str(value).replace("_", " ").title())


def short_status(value: str) -> str:
    return status_label(value).replace("Potential ", "", 1)


def alert_key(row: pd.Series) -> str:
    return f"{row['video_name']}::{row['alert_id']}"


run = scoped_run()
if run is None:
    st.warning("No processed video results were found.")
    st.stop()
alerts = runs_alerts(run)
if alerts.empty:
    st.info(
        "The selected run has no temporal potential alerts. This does not mean "
        "every worker was compliant; it means no alert crossed the persistence "
        "policy.",
        icon=":material/info:",
    )
    st.stop()

counts = review_counts(alerts)
metrics = st.columns(5)
metrics[0].metric("Potential alerts", format_count(len(alerts)))
metrics[1].metric("Supported", format_count(counts["supported"]))
metrics[2].metric("Unsupported", format_count(counts["unsupported"]))
metrics[3].metric("Unlabelable", format_count(counts["unlabelable"]))
metrics[4].metric("Unreviewed", format_count(counts["unreviewed"]))

with st.container(border=True):
    st.subheader("Filters")
    filter_columns = st.columns(4)
    video_options = sorted(alerts["video_name"].astype(str).unique().tolist())
    selected_videos = filter_columns[0].multiselect(
        "Video",
        options=video_options,
        default=video_options,
        key="alerts_video_filter",
    )
    type_options = sorted(
        {
            item.strip()
            for value in alerts["potential_types"].astype(str)
            for item in value.split(";")
            if item.strip()
        }
    )
    selected_types = filter_columns[1].multiselect(
        "Potential type",
        options=type_options,
        format_func=status_label,
        default=type_options,
        key="alerts_type_filter",
    )
    review_options = [item for item in DECISIONS if item in set(alerts["review_decision"])]
    selected_reviews = filter_columns[2].multiselect(
        "Review state",
        options=review_options,
        format_func=lambda value: DECISION_LABELS.get(value, value.title()),
        default=review_options,
        key="alerts_review_filter",
    )
    only_multi = filter_columns[3].toggle(
        "Only multi-worker alerts",
        value=False,
        key="alerts_multi_filter",
        help="Alerts linked to more than one candidate worker ID.",
    )

filtered = alerts[
    alerts["video_name"].astype(str).isin(selected_videos)
    & alerts["review_decision"].isin(selected_reviews)
]
if selected_types:
    filtered = filtered[
        filtered["potential_types"].apply(
            lambda value: bool(
                set(item.strip() for item in str(value).split(";") if item.strip())
                & set(selected_types)
            )
        )
    ]
if only_multi:
    filtered = filtered[
        filtered["worker_ids"].astype(str).apply(
            lambda value: len(
                [item for item in value.replace(",", ";").split(";") if item.strip()]
            )
            > 1
        )
    ]

st.caption(
    f"{len(filtered):,} of {len(alerts):,} alerts match the current filters. "
    "Identity remains unverified for every alert."
)
if filtered.empty:
    st.warning("No alerts match the current filters.")
    st.stop()

filtered = filtered.sort_values(
    ["start_time_seconds", "video_name"], ascending=[False, True]
).reset_index(drop=True)
filtered["_key"] = filtered.apply(alert_key, axis=1)
selection = st.selectbox(
    "Select a potential alert",
    options=filtered["_key"].tolist(),
    format_func=lambda key: (
        f"{filtered.loc[filtered['_key'] == key, 'video_name'].iloc[0]} · "
        f"{key.split('::')[1]} · "
        f"{status_label(filtered.loc[filtered['_key'] == key, 'potential_types'].iloc[0])}"
    ),
    key="alert_selection",
)
selected_row = filtered[filtered["_key"] == selection].iloc[0]

alert_preview = alert_table_frame(filtered.head(200))[
    [
        "Alert",
        "Video",
        "Track",
        "Potential type",
        "Start",
        "End",
        "Review",
        "Identity",
    ]
]
st.dataframe(
    alert_preview,
    hide_index=True,
    width="stretch",
    column_config={
        "Alert": st.column_config.TextColumn(width="small"),
        "Video": st.column_config.TextColumn(width="medium"),
        "Track": st.column_config.TextColumn(width="small"),
        "Potential type": st.column_config.TextColumn(width="large"),
        "Start": st.column_config.TextColumn(width="small"),
        "End": st.column_config.TextColumn(width="small"),
        "Review": st.column_config.TextColumn(width="small"),
        "Identity": st.column_config.TextColumn(width="small"),
    },
)
if len(filtered) > 200:
    st.caption("The table preview is limited to 200 alerts; the selector includes all matches.")

video = next(
    (item for item in run.videos if item.name == selected_row["video_name"]),
    None,
)
if video is None:
    st.warning("The source video for this alert is unavailable.")
    st.stop()
video_frames = frames_for(video)
start = float(selected_row.get("start_time_seconds", 0.0) or 0.0)
end = float(selected_row.get("end_time_seconds", 0.0) or 0.0)
duration = max(0.0, end - start)
observations = int(float(selected_row.get("observations", 0) or 0))
potential_observations = int(
    float(selected_row.get("potential_observations", 0) or 0)
)

st.subheader(f"Alert {selected_row['alert_id']}")
detail_metrics = st.columns(5)
detail_metrics[0].metric(
    "Potential type",
    short_status(str(selected_row["potential_types"]).split(";")[0]),
)
detail_metrics[1].metric("Candidate track", str(selected_row["track_id"]))
detail_metrics[2].metric("Duration", format_duration(duration))
detail_metrics[3].metric("Observations", format_count(observations))
detail_metrics[4].metric(
    "Potential share",
    format_percent(
        potential_observations / observations if observations else 0.0
    ),
)
st.caption(
    f"Video: {video.name} · Start: {start:.2f}s · "
    f"End: {end:.2f}s · End reason: "
    f"{str(selected_row.get('end_reason', '')).replace('_', ' ').title()} · "
    f"Identity: not verified"
)

player, evidence = st.columns([1.4, 1.0], gap="large")
with player:
    options = []
    if video.annotated_path is not None:
        options.append("Annotated")
    if video.source_path is not None:
        options.append("Original")
    if options:
        source = st.segmented_control(
            "Playback source",
            options=options,
            default=options[0],
            label_visibility="collapsed",
            key=f"alert_source_{video.key}",
        )
        path = video.annotated_path if source == "Annotated" else video.source_path
        if path is not None:
            st.video(str(path), start_time=int(start), format="video/mp4")
            st.caption(f"{source} · playback starts at the alert.")
    else:
        st.info("No playable video artifact is available.")

with evidence:
    with st.container(border=True):
        st.subheader("Human review")
        alert_id = str(selected_row["alert_id"])
        video_name = str(selected_row["video_name"])
        key_suffix = f"{video_name}_{alert_id}".replace(" ", "_")
        current_decision = str(selected_row.get("review_decision", "unreviewed"))
        current_notes = str(selected_row.get("review_notes", ""))
        decision = st.radio(
            "Decision",
            options=DECISIONS,
            index=DECISIONS.index(current_decision)
            if current_decision in DECISIONS
            else 0,
            format_func=lambda value: DECISION_LABELS[value],
            horizontal=True,
            key=f"alert_decision_{key_suffix}",
            help=(
                "Supported: the evidence is consistent with a potential PPE "
                "issue. Unsupported: it is not. Unlabelable: the footage does "
                "not contain enough evidence."
            ),
        )
        notes = st.text_area(
            "Review notes",
            value=current_notes,
            placeholder="Optional: describe what you saw in the footage.",
            key=f"alert_notes_{key_suffix}",
        )
        if st.button(
            "Save review decision",
            type="primary",
            icon=":material/save:",
            width="stretch",
        ):
            save_decision(
                run.run_id,
                video_name,
                alert_id,
                decision,
                notes,
            )
            st.toast("Review decision saved.", icon=":material/check_circle:")
            st.rerun()
        if current_decision == "supported":
            st.success(
                "This alert has been marked human-supported. It remains a "
                "reviewed potential event, not an identity-verified violation.",
                icon=":material/verified:",
            )
        elif current_decision == "unreviewed":
            st.info(
                "No human decision has been saved for this alert.",
                icon=":material/pending:",
            )
        identity = str(selected_row.get("identity_confirmed", "")).strip().lower()
        if identity in {"true", "1", "yes"}:
            st.warning(
                "The source row claims identity confirmation. The dashboard "
                "does not treat this as identity verification."
            )

if not video_frames.empty:
    track_value = str(selected_row["track_id"])
    track_frames = video_frames[
        video_frames["track_id"].astype(str) == track_value
    ].copy()
    if not track_frames.empty:
        pad = 20.0
        window = track_frames[
            track_frames["timestamp_seconds"].between(
                max(0.0, start - pad),
                (end if end > 0 else start) + pad,
            )
        ].copy()
        if window.empty:
            window = track_frames
        window = window.sort_values("timestamp_seconds")
        window["Status"] = window["frame_status"].apply(status_label)
        window["next_time"] = window["timestamp_seconds"].shift(-1)
        window["next_time"] = window["next_time"].fillna(
            window["timestamp_seconds"] + 0.5
        )
        bands = (
            alt.Chart(window)
            .mark_bar()
            .encode(
                x=alt.X("timestamp_seconds:Q", title="Video time (seconds)"),
                x2="next_time:Q",
                y=alt.Y(
                    "Status:N",
                    title=None,
                    sort=list(STATUS_COLORS),
                ),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=list(STATUS_COLORS),
                        range=list(STATUS_COLORS.values()),
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("timestamp_seconds:Q", title="Second", format=".2f"),
                    alt.Tooltip("Status:N"),
                    alt.Tooltip("potential_ratio:Q", title="Potential ratio"),
                    alt.Tooltip("alert_id:N", title="Alert"),
                ],
            )
        )
        rules = (
            alt.Chart(
                pd.DataFrame(
                    {
                        "time": [start, end] if end > 0 else [start],
                        "label": ["Alert start", "Alert end"] if end > 0 else ["Alert start"],
                    }
                )
            )
            .mark_rule(color="#ffffff", strokeDash=[4, 4], opacity=0.65)
            .encode(x="time:Q", tooltip=["label:N", alt.Tooltip("time:Q", format=".2f")])
        )
        st.subheader("Nearby track status")
        st.altair_chart(
            (bands + rules).properties(height=180),
            width="stretch",
        )
        st.caption(
            f"Status for candidate track {track_value} around the alert window. "
            "A dashed line marks the recorded alert start or end."
        )

        evidence_frames = window[
            window["timestamp_seconds"].between(start, end if end > 0 else start + 1)
        ].copy()
        if evidence_frames.empty:
            evidence_frames = window.head(20)
        evidence_frames["Time"] = evidence_frames["timestamp_seconds"].apply(
            lambda value: f"{float(value):.2f}s"
        )
        evidence_frames["Status"] = evidence_frames["frame_status"].apply(status_label)
        evidence_frames["Helmet"] = evidence_frames["helmet_status"].apply(status_label)
        evidence_frames["Vest"] = evidence_frames["vest_status"].apply(status_label)
        evidence_frames["Temporal"] = (
            evidence_frames["temporal_status"]
            .astype(str)
            .str.replace("_", " ")
            .str.title()
        )
        st.dataframe(
            evidence_frames[
                [
                    "Time",
                    "Status",
                    "Helmet",
                    "Vest",
                    "Temporal",
                    "potential_ratio",
                    "worker_id",
                ]
            ].rename(
                columns={
                    "potential_ratio": "Potential ratio",
                    "worker_id": "Worker candidate",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Potential ratio": st.column_config.NumberColumn(format="%.3f")
            },
        )

st.info(
    "Potential alert types come from instantaneous PPE evidence that persisted "
    "across the temporal window. Human-supported means a reviewer found the "
    "evidence consistent with the alert; it is not a confirmed identity or a "
    "validated accuracy result.",
    icon=":material/info:",
)
