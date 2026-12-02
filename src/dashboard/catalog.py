"""Read-only catalog for processed SiteSentinel video results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.dashboard.config import PROJECT_ROOT, dashboard_root, output_root
from src.violation import (
    OVERALL_COMPLIANT,
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_STATUSES,
    OVERALL_UNCERTAIN,
)
from src.video.types import TEMPORAL_PERSISTENT_POTENTIAL

POTENTIAL_STATUSES = (
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_MISSING_BOTH,
)

STATUS_LABELS = {
    OVERALL_COMPLIANT: "Compliant",
    OVERALL_MISSING_HELMET: "Potential Missing Helmet",
    OVERALL_MISSING_VEST: "Potential Missing Vest",
    OVERALL_MISSING_BOTH: "Potential Missing Both",
    OVERALL_UNCERTAIN: "Uncertain",
}

TEXT_COLUMNS = [
    "video",
    "track_id",
    "worker_id",
    "frame_status",
    "overall_status",
    "overall_reason",
    "helmet_status",
    "helmet_reason",
    "vest_status",
    "vest_reason",
    "temporal_status",
    "alert_id",
    "alert_end_reason",
    "identity_confirmed",
    "potential_types",
]

NUMERIC_COLUMNS = [
    "frame_index",
    "timestamp_seconds",
    "processed_index",
    "person_confidence",
    "helmet_confidence",
    "vest_confidence",
    "potential_ratio",
    "window_observations",
    "potential_observations",
    "compliant_observations",
    "uncertain_observations",
    "alert_start_frame",
    "alert_start_time_seconds",
    "alert_last_frame",
    "alert_end_frame",
    "alert_end_time_seconds",
]


@dataclass
class VideoRecord:
    key: str
    name: str
    run_id: str
    output_dir: Path
    source_path: Path | None
    annotated_path: Path | None
    frames_csv: Path | None
    alerts_csv: Path | None
    tracks_csv: Path | None
    detections_csv: Path | None
    metadata: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return float(self.summary.get("duration_seconds", 0.0) or 0.0)

    @property
    def processed_frames(self) -> int:
        return int(float(self.summary.get("processed_frames", 0) or 0))

    @property
    def track_count(self) -> int:
        return int(float(self.summary.get("tracks", 0) or 0))

    @property
    def alert_count(self) -> int:
        return int(float(self.summary.get("alerts", 0) or 0))


@dataclass
class RunRecord:
    run_id: str
    label: str
    root: Path
    kind: str
    priority: int
    experimental: bool
    profile: str
    profile_label: str
    caveat: str
    created_utc: str
    videos: list[VideoRecord]
    totals: dict
    configuration: dict

    @property
    def video_count(self) -> int:
        return len(self.videos)

    @property
    def video_names(self) -> list[str]:
        return [video.name for video in self.videos]

    @property
    def processed_frames(self) -> int:
        return int(self.totals.get("processed_frames", 0) or 0)

    @property
    def track_count(self) -> int:
        return int(self.totals.get("tracks", 0) or 0)

    @property
    def alert_count(self) -> int:
        return int(self.totals.get("alerts", 0) or 0)

    @property
    def duration_seconds(self) -> float:
        return float(self.totals.get("duration_seconds", 0.0) or 0.0)

    @property
    def potential_observations(self) -> int:
        return int(self.totals.get("potential_observations", 0) or 0)


def _resolve_path(value) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _read_json(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_summary(path: Path) -> list[dict]:
    try:
        frame = pd.read_csv(path).fillna("")
    except (OSError, pd.errors.EmptyDataError):
        return []
    return frame.to_dict("records")


def _first_existing(paths: list[Path | None]) -> Path | None:
    for path in paths:
        if path is not None and path.is_file():
            return path
    return None


def _observation_count(video: VideoRecord, key: str) -> int:
    if key in video.summary:
        return int(float(video.summary.get(key, 0) or 0))
    if key == "persistent_observations" and "persistent_frame_observations" in video.summary:
        return int(
            float(video.summary.get("persistent_frame_observations", 0) or 0)
        )
    frames = load_frames(video)
    if frames.empty:
        return 0
    if key == "potential_observations":
        return int(frames["frame_status"].isin(POTENTIAL_STATUSES).sum())
    if key == "persistent_observations":
        return int(
            (frames["temporal_status"] == TEMPORAL_PERSISTENT_POTENTIAL).sum()
        )
    return 0


def _kind_for(relative: Path) -> tuple[str, int, str, bool]:
    text = relative.as_posix()
    if text.startswith("dashboard/runs/"):
        return "dashboard", 3, f"Dashboard run · {relative.name}", False
    if "phase8_5_robustness/phase8_temporal_fixed" in text:
        return "baseline", 2, "Phase 8 fixed baseline", False
    if "phase8_independent_testing/videos" in text:
        return "reference", 1, "Phase 8 independent test", False
    if text.startswith("phase6_video_tracking"):
        return "smoke", 0, "Phase 6 smoke run", False
    return "other", 0, relative.name, False


def _summary_paths() -> list[Path]:
    root = output_root()
    paths = [
        root / "phase8_5_robustness" / "phase8_temporal_fixed" / "summary.csv",
        root / "phase8_independent_testing" / "videos" / "summary.csv",
        root / "phase6_video_tracking" / "summary.csv",
    ]
    runs_root = dashboard_root() / "runs"
    if runs_root.is_dir():
        paths.extend(sorted(runs_root.glob("*/summary.csv")))
    return [path for path in paths if path.is_file()]


def _metadata_for_run(root: Path, videos: list[VideoRecord]) -> dict:
    candidates = [
        root / "run_metadata.json",
        root / "videos" / "run_metadata.json",
    ]
    candidates.extend(
        video.output_dir / "run_metadata.json" for video in videos
    )
    metadata = _read_json(_first_existing(candidates))
    if not metadata:
        metadata = _read_json(
            _first_existing(
                [video.output_dir / "video_results.json" for video in videos]
            )
        )
    return metadata


def _video_record(
    row: dict,
    root: Path,
    run_id: str,
) -> VideoRecord:
    source = _resolve_path(row.get("video"))
    name = source.name if source is not None else str(row.get("video", "video"))
    stem = Path(name).stem or "video"
    annotated = _resolve_path(row.get("annotated_video"))
    output_dir = _resolve_path(row.get("output_dir"))
    if output_dir is None and annotated is not None:
        output_dir = annotated.parent
    if output_dir is None:
        output_dir = root / stem
    metadata = _read_json(output_dir / "run_metadata.json")
    if not metadata:
        metadata = _read_json(output_dir / "video_results.json")
    if annotated is None:
        candidate = output_dir / "annotated.mp4"
        annotated = candidate if candidate.is_file() else None
    source_path = _resolve_path(
        metadata.get("metadata", {}).get("path")
    ) or source
    return VideoRecord(
        key=output_dir.name,
        name=name,
        run_id=run_id,
        output_dir=output_dir,
        source_path=source_path if source_path and source_path.is_file() else None,
        annotated_path=annotated if annotated and annotated.is_file() else None,
        frames_csv=(
            output_dir / "frames.csv"
            if (output_dir / "frames.csv").is_file()
            else None
        ),
        alerts_csv=(
            output_dir / "alerts.csv"
            if (output_dir / "alerts.csv").is_file()
            else None
        ),
        tracks_csv=(
            output_dir / "tracks.csv"
            if (output_dir / "tracks.csv").is_file()
            else None
        ),
        detections_csv=(
            output_dir / "detections.csv"
            if (output_dir / "detections.csv").is_file()
            else None
        ),
        metadata=metadata,
        summary=row,
    )


def load_run(summary_path: Path) -> RunRecord | None:
    root = summary_path.parent
    rows = _read_summary(summary_path)
    if not rows:
        return None
    try:
        relative = root.resolve().relative_to(output_root().resolve())
    except ValueError:
        relative = Path(root.name)
    run_id = relative.as_posix()
    kind, priority, label, experimental = _kind_for(relative)
    videos = [_video_record(row, root, run_id) for row in rows]
    metadata = _metadata_for_run(root, videos)
    configuration = metadata.get("configuration", {})
    if not configuration:
        configuration = videos[0].metadata.get("configuration", {})
    profile = str(configuration.get("profile", "production"))
    profile_label = str(
        configuration.get("profile_label", "Production baseline")
    )
    experimental = bool(
        experimental
        or configuration.get("experimental")
        or profile.startswith("ppe_crop")
    )
    caveat = str(configuration.get("profile_caveat", ""))
    created = str(metadata.get("created_utc", ""))
    if not created:
        for video in videos:
            created = str(video.metadata.get("created_utc", ""))
            if created:
                break
    totals = {
        "processed_frames": sum(video.processed_frames for video in videos),
        "tracks": sum(video.track_count for video in videos),
        "alerts": sum(video.alert_count for video in videos),
        "duration_seconds": sum(video.duration_seconds for video in videos),
        "potential_observations": sum(
            _observation_count(video, "potential_observations")
            for video in videos
        ),
        "persistent_observations": sum(
            _observation_count(video, "persistent_observations")
            for video in videos
        ),
    }
    run_totals = metadata.get("totals", {})
    for key in ("processed_frames", "tracks", "alerts"):
        if key in run_totals:
            totals[key] = int(run_totals[key] or 0)
    return RunRecord(
        run_id=run_id,
        label=label,
        root=root,
        kind=kind,
        priority=priority,
        experimental=experimental,
        profile=profile,
        profile_label=profile_label,
        caveat=caveat,
        created_utc=created,
        videos=videos,
        totals=totals,
        configuration=configuration,
    )


def discover_runs() -> list[RunRecord]:
    runs = []
    for path in _summary_paths():
        run = load_run(path)
        if run is not None:
            runs.append(run)
    runs.sort(
        key=lambda run: (
            run.priority,
            run.created_utc or "",
            run.run_id,
        ),
        reverse=True,
    )
    return runs


def default_run(runs: list[RunRecord] | None = None) -> RunRecord | None:
    runs = discover_runs() if runs is None else runs
    return runs[0] if runs else None


def _empty_frames() -> pd.DataFrame:
    return pd.DataFrame(columns=TEXT_COLUMNS + NUMERIC_COLUMNS)


def load_frames(video: VideoRecord) -> pd.DataFrame:
    if video.frames_csv is None:
        return _empty_frames()
    try:
        frame = pd.read_csv(video.frames_csv, low_memory=False)
    except (OSError, pd.errors.EmptyDataError):
        return _empty_frames()
    for column in TEXT_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].fillna("").astype(str)
        else:
            frame[column] = ""
    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(
                frame[column], errors="coerce"
            ).fillna(0.0)
        else:
            frame[column] = 0.0
    if "frame_index" in frame.columns:
        frame = frame.sort_values("frame_index").reset_index(drop=True)
    return frame


def load_tracks(video: VideoRecord) -> pd.DataFrame:
    if video.tracks_csv is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(video.tracks_csv, low_memory=False)
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def load_alerts(video: VideoRecord) -> pd.DataFrame:
    if video.alerts_csv is None:
        return pd.DataFrame()
    try:
        frame = pd.read_csv(video.alerts_csv, low_memory=False)
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()
    frame["video_name"] = video.name
    frame["video_key"] = video.key
    frame["run_id"] = video.run_id
    for column in (
        "alert_id",
        "track_id",
        "potential_types",
        "worker_ids",
        "end_reason",
        "start_time_seconds",
        "end_time_seconds",
        "observations",
        "potential_observations",
        "identity_confirmed",
    ):
        if column not in frame.columns:
            frame[column] = ""
    for column in (
        "start_time_seconds",
        "end_time_seconds",
        "observations",
        "potential_observations",
    ):
        frame[column] = pd.to_numeric(
            frame[column], errors="coerce"
        ).fillna(0.0)
    return frame


def load_run_alerts(run: RunRecord) -> pd.DataFrame:
    frames = [load_alerts(video) for video in run.videos]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_run_frames(run: RunRecord) -> pd.DataFrame:
    frames = [load_frames(video) for video in run.videos]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return _empty_frames()
    return pd.concat(frames, ignore_index=True)


def status_counts(frames: pd.DataFrame) -> dict[str, int]:
    if frames.empty:
        return {status: 0 for status in OVERALL_STATUSES}
    counts = frames["frame_status"].value_counts()
    return {
        status: int(counts.get(status, 0)) for status in OVERALL_STATUSES
    }


def worker_summary(frames: pd.DataFrame) -> pd.DataFrame:
    if frames.empty:
        return pd.DataFrame()
    tracked = frames[frames["track_id"].astype(str).str.strip() != ""].copy()
    if tracked.empty:
        return pd.DataFrame()
    tracked["track_key"] = tracked["track_id"].astype(str)
    rows = []
    for track_key, group in tracked.groupby("track_key", sort=True):
        statuses = group["frame_status"]
        worker_ids = sorted(
            {
                str(value)
                for value in group["worker_id"].tolist()
                if str(value).strip()
            }
        )
        alert_ids = sorted(
            {
                str(value)
                for value in group["alert_id"].tolist()
                if str(value).strip()
            }
        )
        rows.append(
            {
                "track": track_key,
                "worker_candidates": ", ".join(worker_ids) or "—",
                "observations": int(len(group)),
                "first_time": float(group["timestamp_seconds"].min()),
                "last_time": float(group["timestamp_seconds"].max()),
                "compliant": int((statuses == OVERALL_COMPLIANT).sum()),
                "potential": int(statuses.isin(POTENTIAL_STATUSES).sum()),
                "uncertain": int((statuses == OVERALL_UNCERTAIN).sum()),
                "persistent": int(
                    (
                        group["temporal_status"]
                        == TEMPORAL_PERSISTENT_POTENTIAL
                    ).sum()
                ),
                "alerts": len(alert_ids),
                "max_potential_ratio": float(
                    group["potential_ratio"].max()
                ),
                "last_status": str(group["frame_status"].iloc[-1]),
                "alert_ids": alert_ids,
                "worker_ids": worker_ids,
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(
        ["alerts", "potential", "observations"],
        ascending=False,
    ).reset_index(drop=True)


def alerts_by_type(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=["potential_type", "alerts"])
    exploded = alerts.copy()
    exploded["potential_type"] = exploded["potential_types"].apply(
        lambda value: [
            item
            for item in str(value).split(";")
            if item.strip()
        ]
        or ["Unspecified"]
    )
    exploded = exploded.explode("potential_type")
    return (
        exploded.groupby("potential_type", as_index=False)
        .size()
        .rename(columns={"size": "alerts"})
        .sort_values("alerts", ascending=False)
    )


def format_utc(value: str) -> str:
    if not value:
        return "Unknown"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
