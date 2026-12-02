"""Local human-review state for potential safety alerts."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.dashboard.config import dashboard_root

REVIEW_FIELDS = [
    "run_id",
    "video",
    "alert_id",
    "decision",
    "notes",
    "reviewed_utc",
]

DECISIONS = ["unreviewed", "supported", "unsupported", "unlabelable"]
_LOCK = threading.Lock()


def reviews_path() -> Path:
    return dashboard_root() / "reviews.csv"


def load_reviews(path: Path | None = None) -> pd.DataFrame:
    path = path or reviews_path()
    if not path.is_file():
        return pd.DataFrame(columns=REVIEW_FIELDS)
    try:
        frame = pd.read_csv(path, dtype=str).fillna("")
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=REVIEW_FIELDS)
    for column in REVIEW_FIELDS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[REVIEW_FIELDS]


def _write_reviews(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    frame[REVIEW_FIELDS].to_csv(temp, index=False)
    temp.replace(path)


def save_decision(
    run_id: str,
    video: str,
    alert_id: str,
    decision: str,
    notes: str = "",
    path: Path | None = None,
) -> str:
    if decision not in DECISIONS:
        raise ValueError(f"Unsupported review decision: {decision}")
    path = path or reviews_path()
    reviewed = datetime.now(timezone.utc).isoformat()
    with _LOCK:
        frame = load_reviews(path)
        mask = (
            (frame["run_id"] == run_id)
            & (frame["video"] == video)
            & (frame["alert_id"] == alert_id)
        )
        row = {
            "run_id": run_id,
            "video": video,
            "alert_id": alert_id,
            "decision": decision,
            "notes": notes,
            "reviewed_utc": reviewed,
        }
        if mask.any():
            for field, value in row.items():
                frame.loc[mask, field] = value
        else:
            frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
        _write_reviews(frame, path)
    return reviewed


def apply_reviews(
    alerts: pd.DataFrame,
    reviews: pd.DataFrame,
) -> pd.DataFrame:
    if alerts.empty:
        result = alerts.copy()
        result["review_decision"] = pd.Series(dtype=str)
        result["review_notes"] = pd.Series(dtype=str)
        result["reviewed_utc"] = pd.Series(dtype=str)
        return result
    if reviews.empty:
        result = alerts.copy()
        result["review_decision"] = "unreviewed"
        result["review_notes"] = ""
        result["reviewed_utc"] = ""
        return result
    keys = ["run_id", "video_name", "alert_id"]
    review_rows = reviews.rename(columns={"video": "video_name"})[
        keys + ["decision", "notes", "reviewed_utc"]
    ].rename(
        columns={
            "decision": "review_decision",
            "notes": "review_notes",
        }
    )
    merged = alerts.merge(
        review_rows,
        on=keys,
        how="left",
        suffixes=("", "_review"),
    )
    merged["review_decision"] = merged["review_decision"].fillna(
        "unreviewed"
    )
    merged["review_notes"] = merged["review_notes"].fillna("")
    merged["reviewed_utc"] = merged["reviewed_utc"].fillna("")
    return merged


def review_counts(alerts: pd.DataFrame) -> dict[str, int]:
    if alerts.empty or "review_decision" not in alerts.columns:
        return {decision: 0 for decision in DECISIONS}
    counts = alerts["review_decision"].value_counts()
    return {
        decision: int(counts.get(decision, 0)) for decision in DECISIONS
    }
