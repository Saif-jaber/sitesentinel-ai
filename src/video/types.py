"""Data structures for Phase 6 video tracking and temporal assessment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

TEMPORAL_NO_CURRENT_POTENTIAL = "NO_CURRENT_POTENTIAL"
TEMPORAL_FRAME_LEVEL_POTENTIAL = "FRAME_LEVEL_POTENTIAL"
TEMPORAL_PERSISTENT_POTENTIAL = "TEMPORALLY_PERSISTENT_POTENTIAL"
TEMPORAL_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

TEMPORAL_STATUSES = (
    TEMPORAL_NO_CURRENT_POTENTIAL,
    TEMPORAL_FRAME_LEVEL_POTENTIAL,
    TEMPORAL_PERSISTENT_POTENTIAL,
    TEMPORAL_INSUFFICIENT_EVIDENCE,
)


@dataclass
class VideoMetadata:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float
    extension: str

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "fps": round(float(self.fps), 6),
            "frame_count": int(self.frame_count),
            "width": int(self.width),
            "height": int(self.height),
            "duration_seconds": round(float(self.duration_seconds), 6),
            "extension": self.extension,
        }


@dataclass
class VideoConfig:
    tracker: str = "bytetrack.yaml"
    frame_skip: int = 1
    max_processed_frames: int = 0
    resize_width: int = 0
    save_annotated: bool = True
    save_frames_json: bool = True

    def __post_init__(self) -> None:
        self.tracker = str(self.tracker).strip()
        if not self.tracker:
            raise ValueError("tracker must not be empty")
        self.frame_skip = int(self.frame_skip)
        self.max_processed_frames = int(self.max_processed_frames)
        self.resize_width = int(self.resize_width)
        if self.frame_skip <= 0:
            raise ValueError("frame_skip must be positive")
        if self.max_processed_frames < 0:
            raise ValueError("max_processed_frames must be non-negative")
        if self.resize_width < 0:
            raise ValueError("resize_width must be non-negative")
        if not isinstance(self.save_annotated, bool):
            raise ValueError("save_annotated must be a bool")
        if not isinstance(self.save_frames_json, bool):
            raise ValueError("save_frames_json must be a bool")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VideoFrameResult:
    frame_index: int
    timestamp_seconds: float
    processed_index: int
    width: int
    height: int
    persons: list[dict] = field(default_factory=list)
    duplicate_persons: list[dict] = field(default_factory=list)
    ppe_detections: list[dict] = field(default_factory=list)
    workers: list[dict] = field(default_factory=list)
    frame_status_counts: dict[str, int] = field(default_factory=dict)
    scene_vest_evidence_count: int = 0
    scene_head_evidence_count: int = 0
    alerts_started: list[dict] = field(default_factory=list)
    alerts_ended: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_seconds": round(float(self.timestamp_seconds), 6),
            "processed_index": int(self.processed_index),
            "width": int(self.width),
            "height": int(self.height),
            "persons": list(self.persons),
            "duplicate_persons": list(self.duplicate_persons),
            "ppe_detections": list(self.ppe_detections),
            "workers": list(self.workers),
            "frame_status_counts": dict(self.frame_status_counts),
            "scene_vest_evidence_count": int(self.scene_vest_evidence_count),
            "scene_head_evidence_count": int(self.scene_head_evidence_count),
            "alerts_started": list(self.alerts_started),
            "alerts_ended": list(self.alerts_ended),
        }


@dataclass
class VideoProcessingResult:
    metadata: VideoMetadata
    output_dir: Path
    frames: list[VideoFrameResult]
    track_summaries: list[dict]
    alerts: list[dict]
    performance: dict
    errors: list[dict]
    processed_frames: int
    skipped_frames: int
    failed_reads: int
    annotated_path: str = ""
    frames_csv: str = ""
    detections_csv: str = ""
    tracks_csv: str = ""
    alerts_csv: str = ""
    configuration: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self, include_frames: bool = True) -> dict:
        payload = {
            "metadata": self.metadata.to_dict(),
            "configuration": dict(self.configuration),
            "notes": list(self.notes),
            "processed_frames": int(self.processed_frames),
            "skipped_frames": int(self.skipped_frames),
            "failed_reads": int(self.failed_reads),
            "performance": dict(self.performance),
            "track_summaries": list(self.track_summaries),
            "alerts": list(self.alerts),
            "errors": list(self.errors),
            "outputs": {
                "annotated_video": self.annotated_path,
                "frames_csv": self.frames_csv,
                "detections_csv": self.detections_csv,
                "tracks_csv": self.tracks_csv,
                "alerts_csv": self.alerts_csv,
            },
        }
        if include_frames:
            payload["frames"] = [frame.to_dict() for frame in self.frames]
        return payload
