"""Phase 8 independent testing on the four provided videos."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.association import AssociationConfig
from src.detection.pipeline import CombinedDetector, DetectionConfig
from src.video.io import (
    InvalidVideoError,
    UnsupportedVideoError,
    validate_video,
)
from src.video.output import write_phase6_outputs
from src.video.pipeline import process_video
from src.video.temporal import TemporalConfig
from src.video.types import VideoConfig
from src.violation import ViolationConfig

DEFAULT_VIDEO_DIR = PROJECT_ROOT / "datasets" / "independent_testing"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase8_independent_testing"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

PERSON_CONF = 0.35
PPE_CONF = 0.25
ASSOCIATION_SCORE = 0.58
PPE_EVIDENCE_CONF = 0.25
TEMPORAL_HISTORY = 15
TEMPORAL_RESET_AFTER_LOST = 30
TEMPORAL_MIN_OBSERVATIONS = 3
TEMPORAL_MIN_RATIO = 0.60
TEMPORAL_CLEAR_CONFIRM = 2


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "w", encoding="utf-8")

    def write(self, message: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat()}] {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "root": output_dir,
        "videos": output_dir / "videos",
        "frames": output_dir / "frames",
        "reports": output_dir / "reports",
        "logs": output_dir / "logs",
        "per_video": output_dir / "reports" / "per_video",
        "fixtures": output_dir / "logs" / "failure_fixtures",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def natural_key(path: Path) -> list:
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", path.name)
    ]


def find_videos(video_dir: Path) -> list[Path]:
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    videos = [
        path
        for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(videos, key=natural_key)


def safe_stem(path: Path) -> str:
    stem = path.stem.replace(" ", "_")
    return "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in stem
    )


def run_command(command: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def ffprobe_metadata(path: Path) -> dict:
    executable = shutil.which("ffprobe")
    if not executable:
        return {"available": False, "error": "ffprobe not found"}
    command = [
        executable,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    completed = run_command(command)
    payload = {
        "available": True,
        "returncode": completed.returncode,
        "stderr": completed.stderr.strip(),
    }
    if completed.stdout.strip():
        try:
            payload["probe"] = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            payload["parse_error"] = str(error)
    return payload


def rate_to_float(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def ffmpeg_decode_check(path: Path) -> dict:
    executable = shutil.which("ffmpeg")
    if not executable:
        return {"available": False, "error": "ffmpeg not found"}
    command = [
        executable,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-f",
        "null",
        "-",
    ]
    started = time.perf_counter()
    try:
        completed = run_command(command)
        elapsed = time.perf_counter() - started
        lines = [
            line
            for line in completed.stderr.splitlines()
            if line.strip()
        ]
        return {
            "available": True,
            "returncode": completed.returncode,
            "elapsed_seconds": round(elapsed, 6),
            "stderr_lines": lines[-20:],
            "stderr_tail": "\n".join(lines[-20:]),
        }
    except subprocess.TimeoutExpired:
        return {
            "available": True,
            "returncode": None,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "timeout": True,
            "stderr_lines": [],
            "stderr_tail": "ffmpeg decode check timed out",
        }


def opencv_metadata(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    payload = {"opened": capture.isOpened()}
    if not payload["opened"]:
        capture.release()
        return payload
    payload.update(
        {
            "fps": round(float(capture.get(cv2.CAP_PROP_FPS)), 6),
            "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    )
    first_ok, first_frame = capture.read()
    payload["first_frame_read"] = bool(first_ok)
    if first_ok:
        payload["first_frame_shape"] = list(first_frame.shape)
    frame_count = payload["frame_count"]
    if frame_count > 2:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
        middle_ok, _ = capture.read()
        payload["middle_frame_read"] = bool(middle_ok)
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count - 1))
        last_ok, _ = capture.read()
        payload["last_frame_read"] = bool(last_ok)
    capture.release()
    return payload


def inspect_video(path: Path) -> dict:
    ffprobe = ffprobe_metadata(path)
    decode = ffmpeg_decode_check(path)
    opencv = opencv_metadata(path)
    probe = ffprobe.get("probe", {})
    streams = probe.get("streams", [])
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        {},
    )
    audio_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"),
        {},
    )
    format_payload = probe.get("format", {})
    fps = rate_to_float(video_stream.get("r_frame_rate"))
    average_fps = rate_to_float(video_stream.get("avg_frame_rate"))
    duration = 0.0
    for value in (
        format_payload.get("duration"),
        video_stream.get("duration"),
    ):
        try:
            duration = float(value)
            if duration > 0:
                break
        except (TypeError, ValueError):
            pass
    frame_count = 0
    try:
        frame_count = int(video_stream.get("nb_frames", 0))
    except (TypeError, ValueError):
        frame_count = 0
    if frame_count <= 0 and opencv.get("frame_count", 0) > 0:
        frame_count = int(opencv["frame_count"])
    if frame_count <= 0 and duration > 0 and fps > 0:
        frame_count = int(round(duration * fps))
    validation = {"valid": True, "error_type": None, "error": None}
    try:
        validate_video(path)
    except Exception as error:
        validation = {
            "valid": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    decodable = bool(
        opencv.get("opened")
        and opencv.get("first_frame_read")
        and decode.get("returncode") == 0
    )
    return {
        "file": path.name,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "extension": path.suffix.lower(),
        "format_name": format_payload.get("format_name"),
        "format_long_name": format_payload.get("format_long_name"),
        "duration_seconds": round(duration, 6),
        "bit_rate": int(format_payload.get("bit_rate", 0) or 0),
        "video_codec": video_stream.get("codec_name"),
        "video_profile": video_stream.get("profile"),
        "pix_fmt": video_stream.get("pix_fmt"),
        "width": int(video_stream.get("width", 0) or 0),
        "height": int(video_stream.get("height", 0) or 0),
        "r_frame_rate": video_stream.get("r_frame_rate"),
        "avg_frame_rate": video_stream.get("avg_frame_rate"),
        "fps": round(fps, 6),
        "average_fps": round(average_fps, 6),
        "frame_count": frame_count,
        "audio_codec": audio_stream.get("codec_name"),
        "audio_channels": int(audio_stream.get("channels", 0) or 0),
        "audio_sample_rate": int(audio_stream.get("sample_rate", 0) or 0),
        "ffprobe_returncode": ffprobe.get("returncode"),
        "ffprobe_stderr": ffprobe.get("stderr", ""),
        "ffmpeg_decode": decode,
        "opencv": opencv,
        "validation": validation,
        "decodable": decodable,
    }


def config_payload(
    detection: DetectionConfig,
    association: AssociationConfig,
    violation: ViolationConfig,
    temporal: TemporalConfig,
    video: VideoConfig,
    device: str,
) -> dict:
    def convert(value) -> dict:
        method = getattr(value, "to_dict", None)
        if callable(method):
            return method()
        return dict(value.__dict__)

    return {
        "detection": convert(detection),
        "association": convert(association),
        "violation": convert(violation),
        "temporal": convert(temporal),
        "video": convert(video),
        "device": device,
    }


def gpu_snapshot() -> dict:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False}
    command = [
        executable,
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
        "power.draw,power.limit,clocks.sm,clocks.mem,clocks.gr",
        "--format=csv,noheader,nounits",
    ]
    completed = run_command(command)
    return {
        "available": True,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def collect_environment() -> dict:
    import torch
    import ultralytics

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    ffmpeg_version = ""
    if ffmpeg:
        completed = run_command([ffmpeg, "-version"])
        ffmpeg_version = completed.stdout.splitlines()[0] if completed.stdout else ""
    ffprobe_version = ""
    if ffprobe:
        completed = run_command([ffprobe, "-version"])
        ffprobe_version = completed.stdout.splitlines()[0] if completed.stdout else ""
    cuda_available = torch.cuda.is_available()
    return {
        "created_utc": utc_now(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if cuda_available else None
        ),
        "ultralytics": ultralytics.__version__,
        "ffmpeg": ffmpeg,
        "ffmpeg_version": ffmpeg_version,
        "ffprobe": ffprobe,
        "ffprobe_version": ffprobe_version,
        "gpu": gpu_snapshot(),
    }


def box_iou(first: list, second: list) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in first[:4]]
    bx1, by1, bx2, by2 = [float(value) for value in second[:4]]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def analyze_result(result, manifest: dict) -> dict:
    frames = result.frames
    ppe_counts = Counter()
    association_counts = Counter()
    overall_counts = Counter()
    helmet_counts = Counter()
    vest_counts = Counter()
    head_counts = Counter()
    temporal_counts = Counter()
    alert_end_reasons = Counter()
    alert_statuses = Counter()
    alert_potential_types = Counter()
    alert_durations = []
    alert_observations = []
    persons_total = 0
    duplicate_persons_total = 0
    workers_total = 0
    persistent_observations = 0
    tracked_workers_total = 0
    ppe_assigned = 0
    ppe_unassigned = 0
    max_concurrent = 0

    for frame in frames:
        persons_total += len(frame.persons)
        duplicate_persons_total += len(frame.duplicate_persons)
        workers_total += len(frame.workers)
        max_concurrent = max(max_concurrent, len(frame.workers))
        for detection in frame.ppe_detections:
            ppe_counts[str(detection.get("class_name", ""))] += 1
            status = str(detection.get("association_status", "unknown"))
            association_counts[status] += 1
            if detection.get("assigned_worker_id"):
                ppe_assigned += 1
            else:
                ppe_unassigned += 1
        for worker in frame.workers:
            overall_counts[str(worker.get("overall_status", "unknown"))] += 1
            helmet = worker.get("helmet", {}) or {}
            vest = worker.get("vest", {}) or {}
            head = worker.get("head", {}) or {}
            temporal = worker.get("temporal", {}) or {}
            helmet_counts[str(helmet.get("status", "unknown"))] += 1
            vest_counts[str(vest.get("status", "unknown"))] += 1
            head_counts[str(head.get("status", "unknown"))] += 1
            temporal_status = str(temporal.get("temporal_status", "unknown"))
            temporal_counts[temporal_status] += 1
            if temporal_status == "TEMPORALLY_PERSISTENT_POTENTIAL":
                persistent_observations += 1
            if worker.get("track_id") is not None:
                tracked_workers_total += 1

    for alert in result.alerts:
        alert_end_reasons[str(alert.get("end_reason", "unknown"))] += 1
        alert_statuses[str(alert.get("initial_frame_status", "unknown"))] += 1
        for potential_type in alert.get("potential_types", []):
            alert_potential_types[str(potential_type)] += 1
        try:
            duration = float(alert.get("end_time_seconds", 0.0)) - float(
                alert.get("start_time_seconds", 0.0)
            )
            alert_durations.append(max(0.0, duration))
        except (TypeError, ValueError):
            pass
        try:
            alert_observations.append(int(alert.get("observations", 0)))
        except (TypeError, ValueError):
            pass

    tracks = result.track_summaries
    track_observations = []
    track_durations = []
    short_tracks = 0
    single_observation_tracks = 0
    tracks_with_alerts = 0
    for track in tracks:
        try:
            observations = int(track.get("observations", 0))
        except (TypeError, ValueError):
            observations = 0
        track_observations.append(observations)
        if observations < 1:
            single_observation_tracks += 1
        try:
            duration = float(track.get("last_time_seconds", 0.0)) - float(
                track.get("first_time_seconds", 0.0)
            )
            track_durations.append(max(0.0, duration))
            if duration < 1.0:
                short_tracks += 1
        except (TypeError, ValueError):
            pass
        try:
            alert_count = int(track.get("alert_count", 0))
        except (TypeError, ValueError):
            alert_count = 0
        if alert_count > 0:
            tracks_with_alerts += 1

    id_switch_events = 0
    id_switch_details = []
    previous_by_track = {}
    for frame in frames:
        current_by_track = {
            int(person["track_id"]): person
            for person in frame.persons
            if person.get("track_id") is not None
        }
        for track_id, person in current_by_track.items():
            if track_id in previous_by_track:
                continue
            best_iou = 0.0
            best_previous = None
            best_previous_track = None
            for previous_track_id, previous_person in previous_by_track.items():
                overlap = box_iou(person.get("bbox", [0, 0, 0, 0]), previous_person.get("bbox", [0, 0, 0, 0]))
                if overlap > best_iou:
                    best_iou = overlap
                    best_previous = previous_person
                    best_previous_track = previous_track_id
            if best_iou >= 0.5 and best_previous_track is not None:
                id_switch_events += 1
                if len(id_switch_details) < 20:
                    id_switch_details.append(
                        {
                            "frame_index": frame.frame_index,
                            "timestamp_seconds": round(float(frame.timestamp_seconds), 6),
                            "previous_track_id": best_previous_track,
                            "new_track_id": track_id,
                            "iou": round(best_iou, 6),
                        }
                    )
        previous_by_track = current_by_track

    performance = dict(result.performance or {})
    summary = {
        "file": manifest["file"],
        "path": manifest["path"],
        "content_type": "unreviewed",
        "source": {
            "duration_seconds": manifest["duration_seconds"],
            "fps": manifest["fps"],
            "frame_count": manifest["frame_count"],
            "width": manifest["width"],
            "height": manifest["height"],
            "video_codec": manifest["video_codec"],
            "audio_codec": manifest["audio_codec"],
            "bit_rate": manifest["bit_rate"],
            "decodable": manifest["decodable"],
            "decode_warnings": manifest["ffmpeg_decode"].get("stderr_lines", []),
        },
        "processing": {
            "processed_frames": result.processed_frames,
            "skipped_frames": result.skipped_frames,
            "failed_reads": result.failed_reads,
            "processing_wall_seconds": performance.get("wall_seconds"),
            "processing_fps": performance.get("processing_fps"),
            "average_frame_ms": performance.get("average_frame_ms"),
            "output_fps": performance.get("output_fps"),
            "effective_source_fps": performance.get("effective_source_fps"),
            "device": performance.get("device"),
        },
        "detections": {
            "person_detections": persons_total,
            "duplicate_persons_suppressed": duplicate_persons_total,
            "ppe_detections": sum(ppe_counts.values()),
            "helmet_detections": ppe_counts.get("helmet", 0),
            "head_detections": ppe_counts.get("head", 0),
            "vest_detections": ppe_counts.get("vest", 0),
            "ppe_association_status_counts": dict(sorted(association_counts.items())),
            "ppe_assigned": ppe_assigned,
            "ppe_unassigned": ppe_unassigned,
        },
        "worker_observations": {
            "workers_total": workers_total,
            "workers_with_track": tracked_workers_total,
            "overall_status_counts": dict(sorted(overall_counts.items())),
            "helmet_status_counts": dict(sorted(helmet_counts.items())),
            "head_status_counts": dict(sorted(head_counts.items())),
            "vest_status_counts": dict(sorted(vest_counts.items())),
            "temporal_status_counts": dict(sorted(temporal_counts.items())),
            "persistent_observations": persistent_observations,
            "potential_observations": sum(
                count
                for status, count in overall_counts.items()
                if status
                in {
                    "POTENTIAL_MISSING_HELMET",
                    "POTENTIAL_MISSING_VEST",
                    "POTENTIAL_MISSING_BOTH",
                }
            ),
            "compliant_observations": overall_counts.get("COMPLIANT", 0),
            "uncertain_observations": overall_counts.get("UNCERTAIN", 0),
        },
        "tracking": {
            "tracks": len(tracks),
            "tracks_with_alerts": tracks_with_alerts,
            "max_concurrent_workers": max_concurrent,
            "track_observation_median": (
                round(float(statistics.median(track_observations)), 6)
                if track_observations
                else 0.0
            ),
            "track_observation_min": min(track_observations) if track_observations else 0,
            "track_observation_max": max(track_observations) if track_observations else 0,
            "tracks_under_1_second": short_tracks,
            "tracks_with_no_observations": single_observation_tracks,
            "track_duration_median_seconds": (
                round(float(statistics.median(track_durations)), 6)
                if track_durations
                else 0.0
            ),
            "id_switch_events": id_switch_events,
            "id_switch_examples": id_switch_details,
        },
        "alerts": {
            "count": len(result.alerts),
            "end_reason_counts": dict(sorted(alert_end_reasons.items())),
            "alerts_active_at_video_end": alert_end_reasons.get("video_end", 0),
            "initial_status_counts": dict(sorted(alert_statuses.items())),
            "potential_type_counts": dict(sorted(alert_potential_types.items())),
            "duration_median_seconds": (
                round(float(statistics.median(alert_durations)), 6)
                if alert_durations
                else 0.0
            ),
            "duration_max_seconds": (
                round(max(alert_durations), 6) if alert_durations else 0.0
            ),
            "observations_median": (
                round(float(statistics.median(alert_observations)), 6)
                if alert_observations
                else 0.0
            ),
            "alert_details": result.alerts,
        },
        "errors": list(result.errors),
        "annotated_video": result.annotated_path,
        "output_dir": str(result.output_dir),
    }
    return summary


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def flatten_summary(summary: dict) -> dict:
    source = summary["source"]
    processing = summary["processing"]
    detections = summary["detections"]
    observations = summary["worker_observations"]
    tracking = summary["tracking"]
    alerts = summary["alerts"]
    return {
        "video": summary["file"],
        "content_type": summary["content_type"],
        "duration_seconds": source["duration_seconds"],
        "fps": source["fps"],
        "source_frames": source["frame_count"],
        "width": source["width"],
        "height": source["height"],
        "video_codec": source["video_codec"],
        "processed_frames": processing["processed_frames"],
        "processing_fps": processing["processing_fps"],
        "average_frame_ms": processing["average_frame_ms"],
        "tracks": tracking["tracks"],
        "max_concurrent_workers": tracking["max_concurrent_workers"],
        "id_switch_events": tracking["id_switch_events"],
        "person_detections": detections["person_detections"],
        "helmet_detections": detections["helmet_detections"],
        "head_detections": detections["head_detections"],
        "vest_detections": detections["vest_detections"],
        "worker_observations": observations["workers_total"],
        "compliant_observations": observations["compliant_observations"],
        "uncertain_observations": observations["uncertain_observations"],
        "potential_observations": observations["potential_observations"],
        "persistent_observations": observations["persistent_observations"],
        "alerts": alerts["count"],
        "alerts_active_at_video_end": alerts["alerts_active_at_video_end"],
        "errors": len(summary["errors"]),
        "annotated_video": summary["annotated_video"],
    }


def copy_video_reports(summary: dict, paths: dict[str, Path]) -> Path:
    source_dir = Path(summary["output_dir"])
    destination = paths["per_video"] / safe_stem(Path(summary["file"]))
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "summary.json", summary)
    write_json(destination / "alerts.json", summary["alerts"]["alert_details"])
    for name in ("tracks.csv", "alerts.csv"):
        source = source_dir / name
        if source.exists():
            shutil.copy2(source, destination / name)
    return destination


def load_frame_from_video(path: Path, frame_index: int):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
    ok, frame = capture.read()
    capture.release()
    return frame if ok else None


def add_caption(image, text: str):
    array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    bar_height = 28
    canvas = cv2.copyMakeBorder(
        array,
        bar_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    cv2.putText(
        canvas,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def fit_image(image, width: int, height: int):
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    offset_x = (width - image.width) // 2
    offset_y = (height - image.height) // 2
    canvas.paste(image, (offset_x, offset_y))
    return canvas


def make_contact_sheet(entries: list[dict], path: Path, columns: int = 4) -> None:
    cell_width = 360
    cell_height = 290
    rows = max(1, (len(entries) + columns - 1) // columns)
    sheet = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height),
        (12, 12, 12),
    )
    for index, entry in enumerate(entries):
        image = entry["image"]
        frame = fit_image(image, cell_width, cell_height - 28)
        frame = add_caption(frame, entry["caption"])
        column = index % columns
        row = index // columns
        sheet.paste(frame, (column * cell_width, row * cell_height))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def extract_representative_frames(result, summary: dict, paths: dict[str, Path]) -> dict:
    annotated = Path(summary["annotated_video"])
    video_key = safe_stem(Path(summary["file"]))
    output_dir = paths["frames"] / video_key
    output_dir.mkdir(parents=True, exist_ok=True)
    if not annotated.exists():
        return {"frames": [], "contact_sheet": None, "alert_contact_sheet": None}

    frames = result.frames
    if not frames:
        return {"frames": [], "contact_sheet": None, "alert_contact_sheet": None}
    fractions = [0.0, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 0.97]
    indexes = []
    for fraction in fractions:
        index = min(
            len(frames) - 1,
            max(0, int(round(fraction * (len(frames) - 1)))),
        )
        if index not in indexes:
            indexes.append(index)

    entries = []
    frame_rows = []
    for processed_index in indexes:
        frame = frames[processed_index]
        image = load_frame_from_video(annotated, processed_index)
        if image is None:
            continue
        timestamp = float(frame.timestamp_seconds)
        filename = (
            f"{video_key}_f{frame.frame_index:06d}_"
            f"t{timestamp:07.2f}s.jpg"
        )
        destination = output_dir / filename
        cv2.imwrite(str(destination), image)
        image_rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        caption = (
            f"{summary['file']} | frame {frame.frame_index} | "
            f"{timestamp:.2f}s"
        )
        entries.append({"image": image_rgb, "caption": caption})
        frame_rows.append(
            {
                "video": summary["file"],
                "processed_index": processed_index,
                "frame_index": frame.frame_index,
                "timestamp_seconds": round(timestamp, 6),
                "frame_path": str(destination),
                "alert_count": len(frame.alerts_started) + len(frame.alerts_ended),
            }
        )

    contact_path = output_dir / "contact_sheet.jpg"
    if entries:
        make_contact_sheet(entries, contact_path)

    alert_entries = []
    for alert in result.alerts[:8]:
        for label, frame_index in (
            ("start", alert.get("start_frame")),
            ("end", alert.get("end_frame")),
        ):
            if frame_index is None:
                continue
            processed_index = next(
                (
                    frame.processed_index
                    for frame in frames
                    if frame.frame_index == int(frame_index)
                ),
                None,
            )
            if processed_index is None:
                continue
            image = load_frame_from_video(annotated, processed_index)
            if image is None:
                continue
            timestamp = float(alert.get(f"{label}_time_seconds", 0.0))
            filename = (
                f"{video_key}_alert_{alert.get('alert_id', 'unknown')}_"
                f"{label}_f{int(frame_index):06d}_t{timestamp:07.2f}s.jpg"
            )
            destination = output_dir / filename
            cv2.imwrite(str(destination), image)
            image_rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            caption = (
                f"{alert.get('alert_id', 'alert')} {label} | "
                f"frame {int(frame_index)} | {timestamp:.2f}s"
            )
            alert_entries.append({"image": image_rgb, "caption": caption})
            frame_rows.append(
                {
                    "video": summary["file"],
                    "processed_index": processed_index,
                    "frame_index": int(frame_index),
                    "timestamp_seconds": round(timestamp, 6),
                    "frame_path": str(destination),
                    "alert_count": 1,
                }
            )
    alert_contact_path = output_dir / "alert_contact_sheet.jpg"
    if alert_entries:
        make_contact_sheet(alert_entries, alert_contact_path, columns=2)

    write_csv(output_dir / "extracted_frames.csv", frame_rows)
    return {
        "frames": frame_rows,
        "contact_sheet": str(contact_path) if contact_path.exists() else None,
        "alert_contact_sheet": (
            str(alert_contact_path) if alert_contact_path.exists() else None
        ),
    }


def create_no_people_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        24.0,
        (320, 240),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not create synthetic video: {path}")
    try:
        for index in range(48):
            frame = np.full((240, 320, 3), 96, dtype=np.uint8)
            cv2.rectangle(
                frame,
                (20 + index * 2, 120),
                (70 + index * 2, 170),
                (180, 180, 180),
                -1,
            )
            writer.write(frame)
    finally:
        writer.release()


def failure_record(
    name: str,
    expected: str,
    passed: bool,
    observed: str,
    details: dict,
) -> dict:
    return {
        "name": name,
        "expected": expected,
        "passed": bool(passed),
        "observed": observed,
        "details": details,
    }


def run_failure_tests(
    paths: dict[str, Path],
    detection_config: DetectionConfig,
    association_config: AssociationConfig,
    violation_config: ViolationConfig,
    temporal_config: TemporalConfig,
    video_config: VideoConfig,
    detector: CombinedDetector,
    logger: Logger,
) -> list[dict]:
    fixtures = paths["fixtures"]
    fixtures.mkdir(parents=True, exist_ok=True)
    results = []

    invalid_path = fixtures / "does_not_exist.mp4"
    try:
        validate_video(invalid_path)
        invalid_observed = "validation unexpectedly succeeded"
        invalid_passed = False
        invalid_error = None
    except Exception as error:
        invalid_error = type(error).__name__
        invalid_observed = f"{type(error).__name__}: {error}"
        invalid_passed = isinstance(error, FileNotFoundError)
    results.append(
        failure_record(
            "invalid_path",
            "FileNotFoundError before processing",
            invalid_passed,
            invalid_observed,
            {"path": str(invalid_path), "error_type": invalid_error},
        )
    )

    unsupported_path = fixtures / "unsupported.wmv"
    unsupported_path.write_bytes(b"not a video")
    try:
        validate_video(unsupported_path)
        unsupported_observed = "validation unexpectedly succeeded"
        unsupported_passed = False
        unsupported_error = None
    except Exception as error:
        unsupported_error = type(error).__name__
        unsupported_observed = f"{type(error).__name__}: {error}"
        unsupported_passed = isinstance(error, UnsupportedVideoError)
    results.append(
        failure_record(
            "unsupported_format",
            "UnsupportedVideoError before processing",
            unsupported_passed,
            unsupported_observed,
            {"path": str(unsupported_path), "error_type": unsupported_error},
        )
    )

    corrupt_path = fixtures / "corrupt.mp4"
    corrupt_path.write_bytes(b"\x00" * 4096)
    try:
        validate_video(corrupt_path)
        corrupt_observed = "validation unexpectedly succeeded"
        corrupt_passed = False
        corrupt_error = None
    except Exception as error:
        corrupt_error = type(error).__name__
        corrupt_observed = f"{type(error).__name__}: {error}"
        corrupt_passed = isinstance(error, InvalidVideoError)
    results.append(
        failure_record(
            "corrupted_video",
            "InvalidVideoError before processing",
            corrupt_passed,
            corrupt_observed,
            {"path": str(corrupt_path), "error_type": corrupt_error},
        )
    )

    no_people_path = fixtures / "synthetic_no_people.mp4"
    create_no_people_video(no_people_path)
    no_people_output = fixtures / "synthetic_no_people_output"
    try:
        no_people_result = process_video(
            no_people_path,
            no_people_output,
            detection_config=detection_config,
            association_config=association_config,
            violation_config=violation_config,
            temporal_config=temporal_config,
            video_config=video_config,
            detector=detector,
            output_name="synthetic_no_people",
        )
        no_people_passed = (
            no_people_result.processed_frames > 0
            and len(no_people_result.track_summaries) == 0
            and len(no_people_result.alerts) == 0
            and not no_people_result.errors
        )
        no_people_observed = {
            "processed_frames": no_people_result.processed_frames,
            "tracks": len(no_people_result.track_summaries),
            "alerts": len(no_people_result.alerts),
            "errors": no_people_result.errors,
        }
    except Exception as error:
        no_people_passed = False
        no_people_observed = f"{type(error).__name__}: {error}"
    results.append(
        failure_record(
            "no_people",
            "processes frames with zero tracks and zero alerts",
            no_people_passed,
            no_people_observed,
            {"path": str(no_people_path)},
        )
    )

    alert_clip = (
        PROJECT_ROOT
        / "outputs"
        / "phase6_video_tracking"
        / "test_inputs"
        / "sim_multiple_workers.mp4"
    )
    if alert_clip.exists():
        alert_output = fixtures / "video_end_alert_output"
        try:
            alert_result = process_video(
                alert_clip,
                alert_output,
                detection_config=detection_config,
                association_config=association_config,
                violation_config=violation_config,
                temporal_config=temporal_config,
                video_config=video_config,
                detector=detector,
                output_name="video_end_alert",
            )
            video_end_alerts = [
                alert
                for alert in alert_result.alerts
                if alert.get("end_reason") == "video_end"
            ]
            alert_passed = bool(video_end_alerts)
            alert_observed = {
                "alerts": len(alert_result.alerts),
                "alerts_closed_at_video_end": len(video_end_alerts),
                "processed_frames": alert_result.processed_frames,
                "alert_ids": [
                    alert.get("alert_id") for alert in video_end_alerts
                ],
            }
        except Exception as error:
            alert_passed = False
            alert_observed = f"{type(error).__name__}: {error}"
    else:
        alert_passed = False
        alert_observed = f"fixture not found: {alert_clip}"
    results.append(
        failure_record(
            "video_end_while_alert_active",
            "active alert is closed with end_reason=video_end",
            alert_passed,
            alert_observed,
            {"path": str(alert_clip)},
        )
    )

    for record in results:
        logger.write(
            f"failure_test {record['name']}: "
            f"{'PASS' if record['passed'] else 'FAIL'} - {record['observed']}"
        )
    return results


def write_metrics_markdown(
    summaries: list[dict],
    performance: dict,
    failures: list[dict],
    path: Path,
) -> None:
    lines = [
        "# Phase 8 metrics",
        "",
        f"Created: {utc_now()}",
        "",
        "## Per-video summary",
        "",
        "| Video | Content | Duration (s) | Frames | Processing fps | Tracks | Alerts | Potential obs | Persistent obs | ID switches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| {file} | {content} | {duration:.2f} | {frames} | {fps:.2f} | "
            "{tracks} | {alerts} | {potential} | {persistent} | {switches} |".format(
                file=summary["file"],
                content=summary["content_type"],
                duration=summary["source"]["duration_seconds"],
                frames=summary["processing"]["processed_frames"],
                fps=summary["processing"]["processing_fps"] or 0.0,
                tracks=summary["tracking"]["tracks"],
                alerts=summary["alerts"]["count"],
                potential=summary["worker_observations"]["potential_observations"],
                persistent=summary["worker_observations"]["persistent_observations"],
                switches=summary["tracking"]["id_switch_events"],
            )
        )
    lines.extend(
        [
            "",
            "## Performance",
            "",
            f"- Aggregate processing fps: {performance['aggregate_processing_fps']:.4f}",
            f"- Aggregate average frame time: {performance['aggregate_average_frame_ms']:.4f} ms",
            f"- Model load seconds: {performance['model_load_seconds']:.4f}",
            f"- Warmup seconds: {performance['warmup_seconds']:.4f}",
            f"- End-to-end fps including load and warmup: {performance['end_to_end_fps']:.4f}",
            "",
            "## Failure tests",
            "",
            "| Test | Result | Observed |",
            "|---|---|---|",
        ]
    )
    for failure in failures:
        observed = failure["observed"]
        if not isinstance(observed, str):
            observed = json.dumps(observed, default=str)
        lines.append(
            f"| {failure['name']} | "
            f"{'PASS' if failure['passed'] else 'FAIL'} | "
            f"{observed.replace('|', '/')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 8 independent testing on all supplied videos."
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=DEFAULT_VIDEO_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional per-video frame cap for smoke testing only.",
    )
    parser.add_argument(
        "--skip-failure-tests",
        action="store_true",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    paths = ensure_dirs(output_dir)
    logger = Logger(paths["logs"] / "processing.log")
    try:
        logger.write("Phase 8 independent testing started")
        videos = find_videos(args.video_dir)
        logger.write(f"Found {len(videos)} supported videos in {args.video_dir}")
        for video in videos:
            logger.write(f"video: {video}")

        manifest = [inspect_video(video) for video in videos]
        write_json(paths["reports"] / "video_manifest.json", manifest)
        write_csv(
            paths["reports"] / "video_manifest.csv",
            [
                {
                    "file": item["file"],
                    "path": item["path"],
                    "size_bytes": item["size_bytes"],
                    "duration_seconds": item["duration_seconds"],
                    "fps": item["fps"],
                    "average_fps": item["average_fps"],
                    "frame_count": item["frame_count"],
                    "width": item["width"],
                    "height": item["height"],
                    "video_codec": item["video_codec"],
                    "audio_codec": item["audio_codec"],
                    "bit_rate": item["bit_rate"],
                    "decodable": item["decodable"],
                    "decode_warning_count": len(
                        item["ffmpeg_decode"].get("stderr_lines", [])
                    ),
                    "valid": item["validation"]["valid"],
                }
                for item in manifest
            ],
        )
        if not videos:
            logger.write("No supported videos found; stopping")
            return 2
        if len(videos) != 4:
            logger.write(
                f"Expected 4 videos, found {len(videos)}; continuing but report will flag this"
            )
        undecodable = [item["file"] for item in manifest if not item["decodable"]]
        if undecodable:
            logger.write(f"Undecodable videos: {undecodable}")

        environment = collect_environment()
        write_json(paths["logs"] / "environment.json", environment)
        (paths["logs"] / "environment.txt").write_text(
            "\n".join(f"{key}: {value}" for key, value in environment.items()) + "\n",
            encoding="utf-8",
        )

        detection_config = DetectionConfig(
            person_conf=PERSON_CONF,
            ppe_conf=PPE_CONF,
            person_iou=0.70,
            ppe_iou=0.70,
            imgsz=640,
            device="auto",
            batch_size=8,
        )
        association_config = AssociationConfig(
            accept_score=ASSOCIATION_SCORE,
        )
        violation_config = ViolationConfig(
            min_person_confidence=PERSON_CONF,
            min_association_score=ASSOCIATION_SCORE,
            min_ppe_evidence_confidence=PPE_EVIDENCE_CONF,
        )
        temporal_config = TemporalConfig(
            history_window_frames=TEMPORAL_HISTORY,
            reset_after_lost_frames=TEMPORAL_RESET_AFTER_LOST,
            min_potential_observations=TEMPORAL_MIN_OBSERVATIONS,
            min_potential_ratio=TEMPORAL_MIN_RATIO,
            clear_confirm_frames=TEMPORAL_CLEAR_CONFIRM,
        )
        video_config = VideoConfig(
            tracker="bytetrack.yaml",
            frame_skip=1,
            max_processed_frames=max(0, args.max_frames),
            resize_width=0,
            save_annotated=True,
            save_frames_json=True,
        )
        configuration = config_payload(
            detection_config,
            association_config,
            violation_config,
            temporal_config,
            video_config,
            "pending",
        )

        gpu_before_load = gpu_snapshot()
        load_started = time.perf_counter()
        detector = CombinedDetector(detection_config)
        model_load_seconds = time.perf_counter() - load_started
        configuration["device"] = detector.device
        gpu_after_load = gpu_snapshot()
        logger.write(
            f"Models loaded in {model_load_seconds:.3f}s on device {detector.device}"
        )

        warmup_started = time.perf_counter()
        warmup_frame = np.full((640, 640, 3), 114, dtype=np.uint8)
        warmup_frames = 0
        while warmup_frames < 20 or time.perf_counter() - warmup_started < 5.0:
            detector.detect_frame(warmup_frame, image_path="<warmup>")
            warmup_frames += 1
        warmup_seconds = time.perf_counter() - warmup_started
        detector.reset_tracker()
        gpu_after_warmup = gpu_snapshot()
        logger.write(
            f"Warmup completed: {warmup_frames} frames in {warmup_seconds:.3f}s"
        )

        results = []
        errors = []
        process_started = time.perf_counter()
        for index, video in enumerate(videos, start=1):
            logger.write(
                f"Processing {index}/{len(videos)}: {video.name}"
            )
            result = None
            try:
                result = process_video(
                    video,
                    paths["videos"],
                    detection_config=detection_config,
                    association_config=association_config,
                    violation_config=violation_config,
                    temporal_config=temporal_config,
                    video_config=video_config,
                    detector=detector,
                    output_name=safe_stem(video),
                )
                results.append(result)
                logger.write(
                    f"Completed {video.name}: "
                    f"{result.processed_frames} frames, "
                    f"{result.performance.get('processing_fps', 0.0):.2f} fps, "
                    f"{len(result.track_summaries)} tracks, "
                    f"{len(result.alerts)} alerts, "
                    f"{len(result.errors)} errors"
                )
            except Exception as error:
                error_payload = {
                    "video": str(video),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                errors.append(error_payload)
                logger.write(
                    f"FAILED {video.name}: {type(error).__name__}: {error}"
                )
        process_wall_seconds = time.perf_counter() - process_started
        gpu_after_processing = gpu_snapshot()

        write_phase6_outputs(
            results,
            errors,
            configuration,
            paths["videos"],
            model_load_seconds=model_load_seconds,
        )

        summaries = []
        for result in results:
            result_path = Path(result.metadata.path).resolve()
            item = next(
                (
                    entry
                    for entry in manifest
                    if Path(entry["path"]).resolve() == result_path
                ),
                None,
            )
            if item is None:
                item = inspect_video(Path(result.metadata.path))
            summary = analyze_result(result, item)
            summaries.append(summary)
            copy_video_reports(summary, paths)

        total_processed = sum(
            summary["processing"]["processed_frames"] for summary in summaries
        )
        total_processing_wall = sum(
            float(summary["processing"]["processing_wall_seconds"] or 0.0)
            for summary in summaries
        )
        aggregate_processing_fps = (
            total_processed / total_processing_wall
            if total_processing_wall > 0
            else 0.0
        )
        aggregate_average_frame_ms = (
            1000.0 * total_processing_wall / total_processed
            if total_processed > 0
            else 0.0
        )
        end_to_end_seconds = (
            model_load_seconds + warmup_seconds + total_processing_wall
        )
        performance = {
            "created_utc": utc_now(),
            "videos": len(summaries),
            "processed_frames": total_processed,
            "source_frames": sum(
                summary["source"]["frame_count"] for summary in summaries
            ),
            "processing_wall_seconds": round(total_processing_wall, 6),
            "aggregate_processing_fps": round(aggregate_processing_fps, 6),
            "aggregate_average_frame_ms": round(aggregate_average_frame_ms, 6),
            "model_load_seconds": round(model_load_seconds, 6),
            "warmup_seconds": round(warmup_seconds, 6),
            "warmup_frames": warmup_frames,
            "end_to_end_seconds_including_load_and_warmup": round(
                end_to_end_seconds, 6
            ),
            "end_to_end_fps": round(
                total_processed / end_to_end_seconds
                if end_to_end_seconds > 0
                else 0.0,
                6,
            ),
            "orchestration_process_wall_seconds": round(process_wall_seconds, 6),
            "per_video": [
                {
                    "video": summary["file"],
                    "processed_frames": summary["processing"]["processed_frames"],
                    "processing_wall_seconds": summary["processing"][
                        "processing_wall_seconds"
                    ],
                    "processing_fps": summary["processing"]["processing_fps"],
                    "average_frame_ms": summary["processing"]["average_frame_ms"],
                }
                for summary in summaries
            ],
            "gpu_snapshots": {
                "before_load": gpu_before_load,
                "after_load": gpu_after_load,
                "after_warmup": gpu_after_warmup,
                "after_processing": gpu_after_processing,
            },
            "configuration": configuration,
        }

        failures = []
        if not args.skip_failure_tests:
            logger.write("Running failure tests")
            failures = run_failure_tests(
                paths,
                detection_config,
                association_config,
                violation_config,
                temporal_config,
                video_config,
                detector,
                logger,
            )
            write_json(paths["reports"] / "failure_tests.json", failures)

        frame_index_rows = []
        for result, summary in zip(results, summaries):
            extracted = extract_representative_frames(result, summary, paths)
            summary["representative_frames"] = extracted["frames"]
            summary["contact_sheet"] = extracted["contact_sheet"]
            summary["alert_contact_sheet"] = extracted["alert_contact_sheet"]
            if extracted["contact_sheet"]:
                frame_index_rows.append(
                    {
                        "video": summary["file"],
                        "contact_sheet": extracted["contact_sheet"],
                        "alert_contact_sheet": extracted["alert_contact_sheet"] or "",
                    }
                )

        summary_rows = [flatten_summary(summary) for summary in summaries]
        write_csv(paths["root"] / "summary.csv", summary_rows)
        write_csv(paths["reports"] / "summary.csv", summary_rows)
        write_json(paths["reports"] / "performance_summary.json", performance)

        status_rows = []
        ppe_rows = []
        tracking_rows = []
        for summary in summaries:
            source = summary["source"]
            processing = summary["processing"]
            observations = summary["worker_observations"]
            tracking = summary["tracking"]
            alerts = summary["alerts"]
            status_rows.append(
                {
                    "video": summary["file"],
                    "content_type": summary["content_type"],
                    "duration_seconds": source["duration_seconds"],
                    "processed_frames": processing["processed_frames"],
                    "workers_total": observations["workers_total"],
                    "compliant_observations": observations["compliant_observations"],
                    "uncertain_observations": observations["uncertain_observations"],
                    "potential_observations": observations["potential_observations"],
                    "persistent_observations": observations["persistent_observations"],
                    "alerts": alerts["count"],
                    "alerts_active_at_video_end": alerts[
                        "alerts_active_at_video_end"
                    ],
                    "overall_status_counts": json.dumps(
                        observations["overall_status_counts"], sort_keys=True
                    ),
                    "helmet_status_counts": json.dumps(
                        observations["helmet_status_counts"], sort_keys=True
                    ),
                    "vest_status_counts": json.dumps(
                        observations["vest_status_counts"], sort_keys=True
                    ),
                    "temporal_status_counts": json.dumps(
                        observations["temporal_status_counts"], sort_keys=True
                    ),
                }
            )
            ppe_rows.append(
                {
                    "video": summary["file"],
                    "person_detections": summary["detections"]["person_detections"],
                    "duplicate_persons_suppressed": summary["detections"][
                        "duplicate_persons_suppressed"
                    ],
                    "helmet_detections": summary["detections"]["helmet_detections"],
                    "head_detections": summary["detections"]["head_detections"],
                    "vest_detections": summary["detections"]["vest_detections"],
                    "ppe_assigned": summary["detections"]["ppe_assigned"],
                    "ppe_unassigned": summary["detections"]["ppe_unassigned"],
                    "ppe_association_status_counts": json.dumps(
                        summary["detections"]["ppe_association_status_counts"],
                        sort_keys=True,
                    ),
                }
            )
            tracking_rows.append(
                {
                    "video": summary["file"],
                    "tracks": tracking["tracks"],
                    "tracks_with_alerts": tracking["tracks_with_alerts"],
                    "max_concurrent_workers": tracking["max_concurrent_workers"],
                    "track_observation_median": tracking[
                        "track_observation_median"
                    ],
                    "track_observation_min": tracking["track_observation_min"],
                    "track_observation_max": tracking["track_observation_max"],
                    "tracks_under_1_second": tracking["tracks_under_1_second"],
                    "track_duration_median_seconds": tracking[
                        "track_duration_median_seconds"
                    ],
                    "id_switch_events": tracking["id_switch_events"],
                }
            )

        write_csv(paths["reports"] / "status_counts.csv", status_rows)
        write_csv(paths["reports"] / "ppe_counts.csv", ppe_rows)
        write_csv(paths["reports"] / "tracking_analysis.csv", tracking_rows)
        write_csv(paths["reports"] / "extracted_frame_index.csv", frame_index_rows)
        write_csv(
            paths["reports"] / "processing_errors.csv",
            errors,
            ["video", "error_type", "error"],
        )
        write_json(paths["reports"] / "per_video_summaries.json", summaries)

        review_rows = [
            {
                "video": summary["file"],
                "content_type": "",
                "environment": "",
                "camera_view": "",
                "lighting": "",
                "scene_notes": "",
                "observed_failure_modes": "",
            }
            for summary in summaries
        ]
        write_csv(paths["reports"] / "video_review.csv", review_rows)
        write_metrics_markdown(
            summaries,
            performance,
            failures,
            paths["reports"] / "metrics.md",
        )

        logger.write(
            f"Aggregate processing: {total_processed} frames in "
            f"{total_processing_wall:.3f}s = {aggregate_processing_fps:.3f} fps"
        )
        logger.write(
            f"Failure tests: {sum(1 for item in failures if item['passed'])}/"
            f"{len(failures)} passed"
        )
        logger.write("Phase 8 processing complete")
        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
