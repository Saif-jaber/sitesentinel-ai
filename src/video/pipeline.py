"""Phase 6 video processing: detection, tracking, association, and temporal inference."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2

from src.association import AssociationConfig, associate_image
from src.detection import CombinedDetector, DetectionConfig
from src.violation import (
    OVERALL_STATUSES,
    ImageViolationResult,
    ViolationConfig,
    assess_image,
)
from src.video.io import open_video_writer, resize_frame, validate_video
from src.video.output import write_video_outputs
from src.video.temporal import (
    POTENTIAL_OVERALL_STATUSES,
    TemporalAssessment,
    TemporalConfig,
    TemporalTracker,
)
from src.video.types import (
    TEMPORAL_INSUFFICIENT_EVIDENCE,
    VideoConfig,
    VideoFrameResult,
    VideoProcessingResult,
)
from src.video.visualization import draw_frame_annotation


class VideoProcessingError(Exception):
    """Raised when a video cannot be processed into a usable result."""


def _missing_track_assessment(
    worker_id: str,
    config: TemporalConfig,
) -> TemporalAssessment:
    return TemporalAssessment(
        track_id=None,
        worker_id=worker_id,
        temporal_status=TEMPORAL_INSUFFICIENT_EVIDENCE,
        reasons=["missing_track_id"],
        window_frames=config.history_window_frames,
        window_observations=0,
        potential_observations=0,
        compliant_observations=0,
        uncertain_observations=0,
        potential_ratio=0.0,
        alert_active=False,
    )


def _detection_payload(record) -> dict:
    payload = record.to_dict()
    detection = record.detection
    payload.update(
        {
            "detector": detection.detector,
            "class_id": int(detection.class_id),
            "x1": round(float(detection.x1), 2),
            "y1": round(float(detection.y1), 2),
            "x2": round(float(detection.x2), 2),
            "y2": round(float(detection.y2), 2),
            "track_id": (
                int(detection.track_id)
                if detection.track_id is not None
                else None
            ),
        }
    )
    return payload


def _person_payload(person) -> dict:
    payload = person.to_dict()
    payload["track_id"] = (
        int(person.detection.track_id)
        if person.detection.track_id is not None
        else None
    )
    payload["person_candidate"] = True
    payload["identity_confirmed"] = False
    if person.detection.recovery_candidate:
        payload["recovery_candidate"] = True
    return payload


def _build_frame_payloads(
    association,
    violation: ImageViolationResult,
    tracker: TemporalTracker,
    temporal_config: TemporalConfig,
    frame_index: int,
    timestamp_seconds: float,
    width: int,
    height: int,
    processed_index: int,
    alert_events: Sequence[TemporalAssessment],
) -> VideoFrameResult:
    violation_by_worker = {
        worker.worker_id: worker for worker in violation.workers
    }
    workers_payload: list[dict] = []
    started: list[dict] = list(
        assessment.to_dict()
        for assessment in alert_events
        if assessment.alert_started
    )
    ended: list[dict] = list(
        assessment.to_dict()
        for assessment in alert_events
        if assessment.alert_ended
    )

    for worker_assoc in association.workers:
        worker_violation = violation_by_worker.get(worker_assoc.worker_id)
        if worker_violation is None:
            continue
        track_id = worker_assoc.person.track_id
        if track_id is None:
            temporal = _missing_track_assessment(
                worker_assoc.worker_id,
                temporal_config,
            )
        else:
            temporal = tracker.update(
                track_id=int(track_id),
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                overall_status=worker_violation.overall_status,
                helmet_status=worker_violation.helmet.status,
                vest_status=worker_violation.vest.status,
                worker_id=worker_assoc.worker_id,
                person_confidence=float(worker_assoc.person.confidence),
            )
        if temporal.alert_started:
            started.append(temporal.to_dict())
        if temporal.alert_ended:
            ended.append(temporal.to_dict())

        payload = worker_violation.to_dict()
        payload["track_id"] = (
            int(track_id) if track_id is not None else None
        )
        payload["frame_status"] = worker_violation.overall_status
        payload["frame_status_is_potential"] = (
            worker_violation.overall_status in POTENTIAL_OVERALL_STATUSES
        )
        payload["temporal"] = temporal.to_dict()
        if worker_assoc.person.partial_candidate:
            payload["partial_candidate"] = True
        if worker_assoc.person.recovery_candidate:
            payload["recovery_candidate"] = True
        workers_payload.append(payload)

    persons_payload = [
        _person_payload(person) for person in association.persons
    ]
    person_track_by_id = {
        person["person_detection_id"]: person.get("track_id")
        for person in persons_payload
    }
    duplicates_payload: list[dict] = []
    for duplicate in association.duplicates:
        payload = duplicate.to_dict()
        payload["track_id"] = person_track_by_id.get(
            duplicate.person_detection_id
        )
        duplicates_payload.append(payload)

    return VideoFrameResult(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        processed_index=processed_index,
        width=width,
        height=height,
        persons=persons_payload,
        duplicate_persons=duplicates_payload,
        ppe_detections=[
            _detection_payload(record) for record in association.detections
        ],
        workers=workers_payload,
        frame_status_counts={
            status: violation.count_status(status) for status in OVERALL_STATUSES
        },
        scene_vest_evidence_count=violation.scene_vest_evidence_count,
        scene_head_evidence_count=violation.scene_head_evidence_count,
        alerts_started=started,
        alerts_ended=ended,
    )


def _configuration_payload(
    detection_config: DetectionConfig,
    association_config: AssociationConfig,
    violation_config: ViolationConfig,
    temporal_config: TemporalConfig,
    video_config: VideoConfig,
    device: str,
) -> dict:
    return {
        "device": device,
        "tracker": video_config.tracker,
        "detection": asdict(detection_config),
        "association": asdict(association_config),
        "violation": asdict(violation_config),
        "temporal": temporal_config.to_dict(),
        "video": video_config.to_dict(),
    }


def process_video(
    video_path: Path | str,
    output_dir: Path | str,
    detection_config: DetectionConfig | None = None,
    association_config: AssociationConfig | None = None,
    violation_config: ViolationConfig | None = None,
    temporal_config: TemporalConfig | None = None,
    video_config: VideoConfig | None = None,
    detector: CombinedDetector | None = None,
    output_name: str | None = None,
    write_outputs: bool = True,
    progress_callback: Callable[[dict], None] | None = None,
) -> VideoProcessingResult:
    """Process one video and return structured frame, track, and alert results."""
    path = Path(video_path)
    output_dir = Path(output_dir)
    detection_config = detection_config or DetectionConfig()
    association_config = association_config or AssociationConfig()
    violation_config = violation_config or ViolationConfig()
    temporal_config = temporal_config or TemporalConfig()
    video_config = video_config or VideoConfig()
    metadata = validate_video(path)

    owns_detector = detector is None
    if detector is None:
        detector = CombinedDetector(detection_config)
    device = detector.device
    detector.reset_tracker()

    video_output_dir = output_dir / (output_name or path.stem)
    video_output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = video_output_dir / "annotated.mp4"
    writer = None

    tracker = TemporalTracker(temporal_config)
    frames: list[VideoFrameResult] = []
    errors: list[dict] = []
    processed_frames = 0
    skipped_frames = 0
    failed_reads = 0
    last_frame_index = -1
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoProcessingError(f"OpenCV could not open video: {path}")

    started_at = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                if (
                    metadata.frame_count > 0
                    and last_frame_index + 1 < metadata.frame_count
                ):
                    failed_reads += 1
                    errors.append(
                        {
                            "path": str(path),
                            "error": (
                                "Frame read failed before the reported frame count: "
                                f"next_frame={last_frame_index + 1}, "
                                f"reported={metadata.frame_count}"
                            ),
                        }
                    )
                break
            last_frame_index += 1
            if last_frame_index % video_config.frame_skip != 0:
                skipped_frames += 1
                continue
            if (
                video_config.max_processed_frames > 0
                and processed_frames >= video_config.max_processed_frames
            ):
                break

            frame = resize_frame(frame, video_config.resize_width)
            height, width = frame.shape[:2]
            timestamp_seconds = last_frame_index / metadata.fps
            detection = detector.detect_tracked_frame(
                frame,
                image_path=f"{path}#frame={last_frame_index}",
                tracker=video_config.tracker,
            )
            association = associate_image(detection, association_config)
            violation = assess_image(association, violation_config)

            alert_events = list(
                tracker.expire(last_frame_index, timestamp_seconds)
            )
            frame_result = _build_frame_payloads(
                association=association,
                violation=violation,
                tracker=tracker,
                temporal_config=temporal_config,
                frame_index=last_frame_index,
                timestamp_seconds=timestamp_seconds,
                width=int(width),
                height=int(height),
                processed_index=processed_frames,
                alert_events=alert_events,
            )
            frames.append(frame_result)

            if video_config.save_annotated:
                output_fps = metadata.fps / video_config.frame_skip
                annotated = draw_frame_annotation(
                    frame,
                    frame_result,
                    path.name,
                    metadata.fps,
                )
                if writer is None:
                    writer = open_video_writer(
                        annotated_path,
                        fps=output_fps,
                        width=int(annotated.shape[1]),
                        height=int(annotated.shape[0]),
                    )
                writer.write(annotated)
            processed_frames += 1
            if progress_callback is not None:
                try:
                    progress_callback(
                        {
                            "video_path": str(path),
                            "video_name": path.name,
                            "frame_index": int(last_frame_index),
                            "processed_frames": int(processed_frames),
                            "source_frames": int(metadata.frame_count),
                            "fraction": (
                                min(1.0, processed_frames / metadata.frame_count)
                                if metadata.frame_count > 0
                                else 0.0
                            ),
                            "timestamp_seconds": round(
                                float(timestamp_seconds), 6
                            ),
                        }
                    )
                except Exception:
                    pass
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if owns_detector:
            detector.reset_tracker()

    if processed_frames == 0:
        raise VideoProcessingError(f"No frames could be processed from {path}")

    finalized = tracker.finalize(reason="video_end")
    if frames and finalized:
        frames[-1].alerts_ended.extend(
            assessment.to_dict() for assessment in finalized
        )

    wall_seconds = time.perf_counter() - started_at
    processing_fps = processed_frames / wall_seconds if wall_seconds > 0 else 0.0
    average_frame_ms = (
        1000.0 * wall_seconds / processed_frames if processed_frames else 0.0
    )
    performance = {
        "wall_seconds": round(float(wall_seconds), 6),
        "processing_fps": round(float(processing_fps), 6),
        "average_frame_ms": round(float(average_frame_ms), 6),
        "original_video_fps": round(float(metadata.fps), 6),
        "source_frame_count": int(metadata.frame_count),
        "processed_frames": int(processed_frames),
        "skipped_frames": int(skipped_frames),
        "failed_reads": int(failed_reads),
        "frame_skip": int(video_config.frame_skip),
        "output_fps": round(
            float(metadata.fps / video_config.frame_skip), 6
        ),
        "effective_source_fps_processed": round(
            float(processed_frames / wall_seconds), 6
        )
        if wall_seconds > 0
        else 0.0,
        "device": device,
        "model_loads": 1 if owns_detector else 0,
    }
    configuration = _configuration_payload(
        detection_config,
        association_config,
        violation_config,
        temporal_config,
        video_config,
        device,
    )
    result = VideoProcessingResult(
        metadata=metadata,
        output_dir=video_output_dir,
        frames=frames,
        track_summaries=tracker.track_summaries(),
        alerts=tracker.alert_dicts(),
        performance=performance,
        errors=errors,
        processed_frames=processed_frames,
        skipped_frames=skipped_frames,
        failed_reads=failed_reads,
        annotated_path=str(annotated_path) if writer is not None else "",
        configuration=configuration,
        notes=[
            "Tracking IDs come from ByteTrack and are not verified worker identities.",
            "FRAME_LEVEL_POTENTIAL is an isolated observation, not a persistent alert.",
            "TEMPORALLY_PERSISTENT_POTENTIAL is still a potential violation requiring human review.",
            "UNCERTAIN and INSUFFICIENT_EVIDENCE are not violation evidence.",
            "Temporal history is bounded and is reset after the configured track-loss period.",
        ],
    )
    if write_outputs:
        write_video_outputs(
            result,
            include_frames=video_config.save_frames_json,
        )
    return result


def process_videos(
    video_paths: Iterable[Path | str],
    output_dir: Path | str,
    detection_config: DetectionConfig | None = None,
    association_config: AssociationConfig | None = None,
    violation_config: ViolationConfig | None = None,
    temporal_config: TemporalConfig | None = None,
    video_config: VideoConfig | None = None,
    detector: CombinedDetector | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> tuple[list[VideoProcessingResult], list[dict], float]:
    """Process zero or more videos with one loaded detector.

    Returns (results, errors, model_load_seconds). Per-video failures are
    captured in errors so a batch can continue.
    """
    output_dir = Path(output_dir)
    video_paths = [Path(path) for path in video_paths]
    video_count = len(video_paths)
    detection_config = detection_config or DetectionConfig()
    association_config = association_config or AssociationConfig()
    violation_config = violation_config or ViolationConfig()
    temporal_config = temporal_config or TemporalConfig()
    video_config = video_config or VideoConfig()

    model_load_seconds = 0.0
    if detector is None:
        load_started = time.perf_counter()
        detector = CombinedDetector(detection_config)
        model_load_seconds = time.perf_counter() - load_started

    results: list[VideoProcessingResult] = []
    errors: list[dict] = []
    used_names: dict[str, int] = {}
    for video_index, path in enumerate(video_paths):
        stem = path.stem or "video"
        count = used_names.get(stem, 0) + 1
        used_names[stem] = count
        output_name = stem if count == 1 else f"{stem}_{count}"
        video_callback = None
        if progress_callback is not None:
            def video_callback(
                payload: dict,
                *,
                index: int = video_index,
                count: int = video_count,
            ) -> None:
                enriched = dict(payload)
                enriched["video_index"] = index
                enriched["video_count"] = count
                fraction = float(enriched.get("fraction", 0.0))
                enriched["overall_fraction"] = (
                    (index + fraction) / count if count > 0 else 0.0
                )
                try:
                    progress_callback(enriched)
                except Exception:
                    pass
        try:
            result = process_video(
                path,
                output_dir,
                detection_config=detection_config,
                association_config=association_config,
                violation_config=violation_config,
                temporal_config=temporal_config,
                video_config=video_config,
                detector=detector,
                output_name=output_name,
                progress_callback=video_callback,
            )
            results.append(result)
        except Exception as exc:
            errors.append(
                {
                    "path": str(path),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    if detector is not None:
        detector.reset_tracker()
    return results, errors, model_load_seconds
