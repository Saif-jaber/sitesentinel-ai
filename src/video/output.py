"""Structured JSON and CSV writers for Phase 6 video results."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from src.violation import (
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
)
from src.video.types import VideoProcessingResult

POTENTIAL_OVERALL_STATUSES = (
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_MISSING_BOTH,
)


def _round_or_empty(value) -> float | str:
    if value is None:
        return ""
    return round(float(value), 6)


def _bbox_columns(prefix: str, bbox) -> dict:
    def key(name: str) -> str:
        return f"{prefix}_{name}" if prefix else name

    if bbox is None or len(bbox) != 4:
        return {
            key("x1"): "",
            key("y1"): "",
            key("x2"): "",
            key("y2"): "",
        }
    return {
        key("x1"): bbox[0],
        key("y1"): bbox[1],
        key("x2"): bbox[2],
        key("y2"): bbox[3],
    }


def _worker_csv_row(video_name: str, frame, worker: dict) -> dict:
    temporal = worker.get("temporal", {})
    helmet = worker.get("helmet", {})
    vest = worker.get("vest", {})
    row = {
        "video": video_name,
        "frame_index": frame.frame_index,
        "timestamp_seconds": round(float(frame.timestamp_seconds), 6),
        "processed_index": frame.processed_index,
        "width": frame.width,
        "height": frame.height,
        "track_id": worker.get("track_id") if worker.get("track_id") is not None else "",
        "worker_id": worker.get("worker_id", ""),
        "worker_candidate": True,
        "identity_confirmed": False,
        "person_detection_id": worker.get("person_detection_id", ""),
        "person_confidence": worker.get("person_confidence", ""),
        "frame_status": worker.get("frame_status", ""),
        "overall_status": worker.get("overall_status", ""),
        "overall_reason": worker.get("overall_reason", ""),
        "helmet_status": helmet.get("status", ""),
        "helmet_reason": helmet.get("reason", ""),
        "helmet_confidence": _round_or_empty(
            helmet.get("linked_detection_confidence")
        ),
        "helmet_association_score": _round_or_empty(
            helmet.get("linked_association_score")
        ),
        "vest_status": vest.get("status", ""),
        "vest_reason": vest.get("reason", ""),
        "vest_confidence": _round_or_empty(
            vest.get("linked_detection_confidence")
        ),
        "vest_association_score": _round_or_empty(
            vest.get("linked_association_score")
        ),
        "temporal_status": temporal.get("temporal_status", ""),
        "temporal_reasons": ";".join(temporal.get("reasons", [])),
        "window_frames": temporal.get("window_frames", ""),
        "window_observations": temporal.get("window_observations", ""),
        "potential_observations": temporal.get("potential_observations", ""),
        "compliant_observations": temporal.get("compliant_observations", ""),
        "uncertain_observations": temporal.get("uncertain_observations", ""),
        "potential_ratio": _round_or_empty(temporal.get("potential_ratio")),
        "alert_active": temporal.get("alert_active", False),
        "alert_started": temporal.get("alert_started", False),
        "alert_ended": temporal.get("alert_ended", False),
        "alert_id": temporal.get("alert_id") or "",
        "alert_start_frame": temporal.get("alert_start_frame")
        if temporal.get("alert_start_frame") is not None
        else "",
        "alert_start_time_seconds": _round_or_empty(
            temporal.get("alert_start_time_seconds")
        ),
        "alert_last_frame": temporal.get("alert_last_frame")
        if temporal.get("alert_last_frame") is not None
        else "",
        "alert_end_frame": temporal.get("alert_end_frame")
        if temporal.get("alert_end_frame") is not None
        else "",
        "alert_end_time_seconds": _round_or_empty(
            temporal.get("alert_end_time_seconds")
        ),
        "alert_end_reason": temporal.get("alert_end_reason", ""),
        "recovery_pending": temporal.get("recovery_pending", False),
        "scene_vest_evidence_count": worker.get(
            "scene_vest_evidence_count", ""
        ),
        "scene_head_evidence_count": worker.get(
            "scene_head_evidence_count", ""
        ),
    }
    row.update(_bbox_columns("person", worker.get("person_bbox")))
    return row


def _detection_csv_rows(video_name: str, frame) -> list[dict]:
    rows: list[dict] = []
    for person in frame.persons:
        row = {
            "video": video_name,
            "frame_index": frame.frame_index,
            "timestamp_seconds": round(float(frame.timestamp_seconds), 6),
            "detector": "person_coco",
            "class_id": 0,
            "class_name": "person",
            "detection_id": person.get("person_detection_id", ""),
            "confidence": person.get("person_confidence", ""),
            "track_id": person.get("track_id")
            if person.get("track_id") is not None
            else "",
            "assigned_worker_id": person.get("worker_id") or "",
            "association_score": "",
            "association_status": (
                "duplicate"
                if person.get("duplicate_of_person_detection_id")
                else "person_candidate"
            ),
            "reason": person.get("duplicate_reason") or "",
        }
        row.update(_bbox_columns("", person.get("bbox")))
        rows.append(row)
    for detection in frame.ppe_detections:
        row = {
            "video": video_name,
            "frame_index": frame.frame_index,
            "timestamp_seconds": round(float(frame.timestamp_seconds), 6),
            "detector": detection.get("detector", "ppe_custom"),
            "class_id": detection.get("class_id", ""),
            "class_name": detection.get("class_name", ""),
            "detection_id": detection.get("detection_id", ""),
            "confidence": detection.get("confidence", ""),
            "track_id": detection.get("track_id")
            if detection.get("track_id") is not None
            else "",
            "assigned_worker_id": detection.get("assigned_worker_id") or "",
            "association_score": _round_or_empty(
                detection.get("association_score")
            ),
            "association_status": detection.get("association_status", ""),
            "reason": detection.get("reason", ""),
        }
        row.update(_bbox_columns("", detection.get("bbox")))
        rows.append(row)
    return rows


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def write_video_outputs(
    result: VideoProcessingResult,
    include_frames: bool = True,
) -> dict:
    output_dir = result.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    video_name = result.metadata.path.name

    frame_rows: list[dict] = []
    detection_rows: list[dict] = []
    for frame in result.frames:
        detection_rows.extend(_detection_csv_rows(video_name, frame))
        for worker in frame.workers:
            frame_rows.append(_worker_csv_row(video_name, frame, worker))

    frames_csv = output_dir / "frames.csv"
    detections_csv = output_dir / "detections.csv"
    tracks_csv = output_dir / "tracks.csv"
    alerts_csv = output_dir / "alerts.csv"
    results_json = output_dir / "video_results.json"
    metadata_json = output_dir / "run_metadata.json"

    frame_fields = [
        "video", "frame_index", "timestamp_seconds", "processed_index",
        "width", "height", "track_id", "worker_id", "worker_candidate",
        "identity_confirmed", "person_detection_id", "person_confidence",
        "person_x1", "person_y1", "person_x2", "person_y2",
        "frame_status", "overall_status", "overall_reason",
        "helmet_status", "helmet_reason", "helmet_confidence",
        "helmet_association_score", "vest_status", "vest_reason",
        "vest_confidence", "vest_association_score", "temporal_status",
        "temporal_reasons", "window_frames", "window_observations",
        "potential_observations", "compliant_observations",
        "uncertain_observations", "potential_ratio", "alert_active",
        "alert_started", "alert_ended", "alert_id", "alert_start_frame",
        "alert_start_time_seconds", "alert_last_frame", "alert_end_frame",
        "alert_end_time_seconds", "alert_end_reason", "recovery_pending",
        "scene_vest_evidence_count", "scene_head_evidence_count",
    ]
    _write_csv(frames_csv, frame_fields, frame_rows)

    detection_fields = [
        "video", "frame_index", "timestamp_seconds", "detector", "class_id",
        "class_name", "detection_id", "confidence", "track_id",
        "assigned_worker_id", "association_score", "association_status",
        "reason", "x1", "y1", "x2", "y2",
    ]
    _write_csv(detections_csv, detection_fields, detection_rows)

    track_fields = [
        "track_id", "first_frame", "first_time_seconds", "last_frame",
        "last_time_seconds", "observations", "potential_observations",
        "compliant_observations", "uncertain_observations",
        "max_window_potential_ratio", "alert_count", "alert_ids",
        "last_temporal_status", "last_worker_id", "track_resets_after_loss",
        "identity_confirmed",
    ]
    track_rows = []
    for track in result.track_summaries:
        row = dict(track)
        row["alert_ids"] = ";".join(track.get("alert_ids", []))
        track_rows.append(row)
    _write_csv(tracks_csv, track_fields, track_rows)

    alert_fields = [
        "alert_id", "track_id", "start_frame", "start_time_seconds",
        "last_observed_frame", "last_observed_time_seconds", "end_frame",
        "end_time_seconds", "end_reason", "initial_frame_status",
        "potential_types", "worker_ids", "observations",
        "potential_observations", "identity_confirmed",
    ]
    alert_rows = []
    for alert in result.alerts:
        row = dict(alert)
        row["potential_types"] = ";".join(alert.get("potential_types", []))
        row["worker_ids"] = ";".join(alert.get("worker_ids", []))
        alert_rows.append(row)
    _write_csv(alerts_csv, alert_fields, alert_rows)

    result.frames_csv = str(frames_csv)
    result.detections_csv = str(detections_csv)
    result.tracks_csv = str(tracks_csv)
    result.alerts_csv = str(alerts_csv)

    payload = result.to_dict(include_frames=include_frames)
    payload["created_utc"] = datetime.now(timezone.utc).isoformat()
    payload["phase"] = "6 - video tracking and temporal assessment"
    with open(results_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    metadata_payload = result.to_dict(include_frames=False)
    metadata_payload["created_utc"] = payload["created_utc"]
    metadata_payload["phase"] = payload["phase"]
    with open(metadata_json, "w", encoding="utf-8") as handle:
        json.dump(metadata_payload, handle, indent=2, default=str)
    return payload


def write_phase6_outputs(
    results: Sequence[VideoProcessingResult],
    errors: Sequence[dict],
    configuration: dict,
    output_dir: Path | str,
    model_load_seconds: float = 0.0,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    combined_alerts: list[dict] = []
    for result in results:
        video_name = result.metadata.path.name
        potential_observations = sum(
            int(getattr(frame, "frame_status_counts", {}).get(status, 0) or 0)
            for frame in result.frames
            for status in POTENTIAL_OVERALL_STATUSES
        )
        persistent_observations = sum(
            1
            for frame in result.frames
            for worker in frame.workers
            if worker.get("temporal", {}).get("temporal_status")
            == "TEMPORALLY_PERSISTENT_POTENTIAL"
        )
        summary_rows.append(
            {
                "video": str(result.metadata.path),
                "fps": round(float(result.metadata.fps), 6),
                "source_frames": result.metadata.frame_count,
                "duration_seconds": round(
                    float(result.metadata.duration_seconds), 6
                ),
                "processed_frames": result.processed_frames,
                "skipped_frames": result.skipped_frames,
                "failed_reads": result.failed_reads,
                "tracks": len(result.track_summaries),
                "alerts": len(result.alerts),
                "potential_observations": potential_observations,
                "persistent_observations": persistent_observations,
                "persistent_frame_observations": persistent_observations,
                "processing_fps": result.performance.get("processing_fps"),
                "average_frame_ms": result.performance.get("average_frame_ms"),
                "annotated_video": result.annotated_path,
                "output_dir": str(result.output_dir),
            }
        )
        for alert in result.alerts:
            row = dict(alert)
            row["video"] = str(result.metadata.path)
            combined_alerts.append(row)

    summary_csv = output_dir / "summary.csv"
    _write_csv(
        summary_csv,
        [
            "video", "fps", "source_frames", "duration_seconds",
            "processed_frames", "skipped_frames", "failed_reads", "tracks",
            "alerts", "potential_observations", "persistent_observations",
            "persistent_frame_observations", "processing_fps",
            "average_frame_ms", "annotated_video", "output_dir",
        ],
        summary_rows,
    )
    alerts_csv = output_dir / "alerts.csv"
    alert_fields = [
        "video", "alert_id", "track_id", "start_frame", "start_time_seconds",
        "last_observed_frame", "last_observed_time_seconds", "end_frame",
        "end_time_seconds", "end_reason", "initial_frame_status",
        "potential_types", "worker_ids", "observations",
        "potential_observations", "identity_confirmed",
    ]
    alert_rows = []
    for alert in combined_alerts:
        row = dict(alert)
        row["potential_types"] = ";".join(alert.get("potential_types", []))
        row["worker_ids"] = ";".join(alert.get("worker_ids", []))
        alert_rows.append(row)
    _write_csv(alerts_csv, alert_fields, alert_rows)

    total_processed = sum(result.processed_frames for result in results)
    total_wall = sum(
        float(result.performance.get("wall_seconds", 0.0)) for result in results
    )
    metadata = {
        "phase": "6 - video tracking and temporal assessment",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "model_load_seconds": round(float(model_load_seconds), 6),
        "totals": {
            "videos": len(results),
            "processed_frames": total_processed,
            "skipped_frames": sum(result.skipped_frames for result in results),
            "failed_reads": sum(result.failed_reads for result in results),
            "tracks": sum(len(result.track_summaries) for result in results),
            "alerts": sum(len(result.alerts) for result in results),
            "processing_wall_seconds": round(total_wall, 6),
            "processing_fps": round(total_processed / total_wall, 6)
            if total_wall > 0
            else 0.0,
        },
        "videos": summary_rows,
        "errors": list(errors),
        "notes": [
            "All videos are processed with the existing person and PPE models; no model was retrained.",
            "Track IDs and worker IDs are candidates, not identity-confirmed workers.",
            "TEMPORALLY_PERSISTENT_POTENTIAL is not a confirmed violation.",
            "UNCERTAIN and INSUFFICIENT_EVIDENCE are not violation evidence.",
            "No real-time claim is made; performance is measured on the processed run.",
        ],
    }
    metadata_json = output_dir / "run_metadata.json"
    with open(metadata_json, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    metadata["summary_csv"] = str(summary_csv)
    metadata["alerts_csv"] = str(alerts_csv)
    return metadata
