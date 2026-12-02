"""Phase 7 GPU and video-performance measurements for SiteSentinel AI."""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.association import AssociationConfig, associate_image
from src.detection import CombinedDetector, DetectionConfig
from src.video.io import open_video_writer, resize_frame, validate_video
from src.video.pipeline import _build_frame_payloads
from src.video.temporal import TemporalConfig, TemporalTracker
from src.video.types import VideoConfig
from src.video.visualization import draw_frame_annotation
from src.violation import ViolationConfig, assess_image

OUT = PROJECT_ROOT / "outputs" / "phase7_evaluation" / "performance"
PHASE6_METADATA = PROJECT_ROOT / "outputs" / "phase6_video_tracking" / "run_metadata.json"
PHASE6_INPUTS = PROJECT_ROOT / "outputs" / "phase6_video_tracking" / "test_inputs"
VAL_IMAGES = PROJECT_ROOT / "datasets" / "ppe" / "val" / "images"
IMGSZ = 640


def log(message: str) -> None:
    print(f"[phase7-performance] {message}", flush=True)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_float(value):
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def gpu_query() -> dict:
    fields = [
        "name",
        "clocks.current.graphics",
        "clocks.current.sm",
        "clocks.max.sm",
        "power.draw",
        "power.limit",
        "utilization.gpu",
        "temperature.gpu",
        "pstate",
    ]
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if completed.returncode != 0:
            return {"error": completed.stderr.strip() or "nvidia-smi failed"}
        values = [value.strip() for value in completed.stdout.strip().splitlines()[0].split(",")]
        return dict(zip(fields, values))
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def environment() -> dict:
    payload = {
        "created_utc": now_utc(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu": gpu_query(),
    }
    return payload


class GpuSampler(threading.Thread):
    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.phase = "idle"
        self.samples: list[dict] = []
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def run(self) -> None:
        while not self._stop_event.is_set():
            started = time.perf_counter()
            row = gpu_query()
            with self._lock:
                phase = self.phase
            payload = {
                "timestamp_utc": now_utc(),
                "phase": phase,
                "name": row.get("name", ""),
                "sm_mhz": parse_float(row.get("clocks.current.sm")),
                "graphics_mhz": parse_float(row.get("clocks.current.graphics")),
                "max_sm_mhz": parse_float(row.get("clocks.max.sm")),
                "power_w": parse_float(row.get("power.draw")),
                "power_limit": row.get("power.limit", ""),
                "util_pct": parse_float(row.get("utilization.gpu")),
                "temp_c": parse_float(row.get("temperature.gpu")),
                "pstate": row.get("pstate", ""),
                "error": row.get("error", ""),
            }
            self.samples.append(payload)
            elapsed = time.perf_counter() - started
            self._stop_event.wait(max(0.05, self.interval - elapsed))

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5)


def summarize_samples(samples: list[dict]) -> dict:
    phases = sorted({sample["phase"] for sample in samples})
    payload = {}
    for phase in phases:
        rows = [sample for sample in samples if sample["phase"] == phase]
        sm = [sample["sm_mhz"] for sample in rows if sample["sm_mhz"] is not None]
        power = [sample["power_w"] for sample in rows if sample["power_w"] is not None]
        util = [sample["util_pct"] for sample in rows if sample["util_pct"] is not None]
        payload[phase] = {
            "samples": len(rows),
            "sm_median_mhz": round(statistics.median(sm), 2) if sm else None,
            "sm_min_mhz": min(sm) if sm else None,
            "sm_max_mhz": max(sm) if sm else None,
            "sm_values_mhz": sm,
            "power_median_w": round(statistics.median(power), 2) if power else None,
            "util_median_pct": round(statistics.median(util), 2) if util else None,
        }
    return payload


def summary(values: list[float], count: int | None = None) -> dict:
    values = [value for value in values if value is not None]
    if not values:
        return {"runs": 0}
    values_array = np.asarray(values, dtype=np.float64)
    runs = count or len(values)
    return {
        "runs": runs,
        "mean_ms": round(float(values_array.mean()), 3),
        "median_ms": round(float(np.median(values_array)), 3),
        "p95_ms": round(float(np.percentile(values_array, 95)), 3),
        "min_ms": round(float(values_array.min()), 3),
        "max_ms": round(float(values_array.max()), 3),
    }


def read_val_frames(count: int = 16, size: int = IMGSZ) -> list[np.ndarray]:
    frames = []
    for path in sorted(VAL_IMAGES.iterdir()):
        if not path.is_file():
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(frame)
        if len(frames) >= count:
            break
    if not frames:
        raise RuntimeError(f"No validation frames could be decoded from {VAL_IMAGES}")
    return frames


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(function, repeats: int = 5) -> list[float]:
    times = []
    for _ in range(repeats):
        cuda_sync()
        started = time.perf_counter()
        function()
        cuda_sync()
        times.append(1000.0 * (time.perf_counter() - started))
    return times


def microbenchmark(detector: CombinedDetector, sampler: GpuSampler) -> dict:
    frames = read_val_frames(16, IMGSZ)
    batch = frames[:8]
    person = detector.person_model
    ppe = detector.ppe_model

    def person_run():
        person.predict(
            source=batch,
            classes=[0],
            conf=detector.config.person_conf,
            iou=detector.config.person_iou,
            imgsz=IMGSZ,
            device=detector.device,
            verbose=False,
        )

    def ppe_run():
        ppe.predict(
            source=batch,
            classes=[0, 1, 2],
            conf=detector.config.ppe_conf,
            iou=detector.config.ppe_iou,
            imgsz=IMGSZ,
            device=detector.device,
            verbose=False,
        )

    def both_run():
        person_run()
        ppe_run()

    sampler.set_phase("microbenchmark")
    cuda_sync()
    person_run()
    ppe_run()
    cuda_sync()
    benchmark = {
        "frames_per_batch": len(batch),
        "imgsz": IMGSZ,
        "person_batch": [value / len(batch) for value in timed_call(person_run)],
        "ppe_batch": [value / len(batch) for value in timed_call(ppe_run)],
        "both_batch": [value / len(batch) for value in timed_call(both_run)],
    }

    detector.reset_tracker()
    untracked = []
    tracked = []
    sample_frames = frames[:8]
    for frame in sample_frames:
        cuda_sync()
        started = time.perf_counter()
        detector.detect_frame(frame, image_path="<benchmark-untracked>")
        cuda_sync()
        untracked.append(1000.0 * (time.perf_counter() - started))
    detector.reset_tracker()
    for frame in sample_frames:
        cuda_sync()
        started = time.perf_counter()
        detector.detect_tracked_frame(frame, image_path="<benchmark-tracked>", tracker="bytetrack.yaml")
        cuda_sync()
        tracked.append(1000.0 * (time.perf_counter() - started))
    detector.reset_tracker()

    benchmark["detect_frame_single"] = summary(untracked)
    benchmark["detect_tracked_frame_single"] = summary(tracked)
    benchmark["person_device_after"] = str(next(person.model.parameters()).device)
    benchmark["ppe_device_after"] = str(next(ppe.model.parameters()).device)
    benchmark["cuda_memory_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else None
    benchmark["cuda_max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else None
    return benchmark


def stage_benchmark(
    detector: CombinedDetector,
    sampler: GpuSampler,
) -> tuple[list[dict], list[dict], dict]:
    detection_config = detector.config
    association_config = AssociationConfig()
    violation_config = ViolationConfig()
    temporal_config = TemporalConfig()
    video_config = VideoConfig()
    stage_root = OUT / "stage_runs"
    if stage_root.exists():
        import shutil

        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    video_rows: list[dict] = []
    videos = sorted(path for path in PHASE6_INPUTS.iterdir() if path.suffix.lower() == ".mp4")
    totals = []

    for video_path in videos:
        metadata = validate_video(video_path)
        detector.reset_tracker()
        tracker = TemporalTracker(temporal_config)
        video_dir = stage_root / video_path.stem
        video_dir.mkdir(parents=True, exist_ok=True)
        annotated_path = video_dir / "annotated.mp4"
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open {video_path}")
        writer = None
        frame_index = -1
        processed = 0
        sampler.set_phase(f"stage_{video_path.stem}")
        started_at = time.perf_counter()
        try:
            while True:
                t0 = time.perf_counter()
                ok, frame = capture.read()
                t1 = time.perf_counter()
                if not ok or frame is None:
                    break
                frame_index += 1
                if frame_index % video_config.frame_skip != 0:
                    continue
                if video_config.max_processed_frames > 0 and processed >= video_config.max_processed_frames:
                    break

                frame = resize_frame(frame, video_config.resize_width)
                t2 = time.perf_counter()
                height, width = frame.shape[:2]
                timestamp_seconds = frame_index / metadata.fps
                detection = detector.detect_tracked_frame(
                    frame,
                    image_path=f"{video_path}#frame={frame_index}",
                    tracker=video_config.tracker,
                )
                t3 = time.perf_counter()
                association = associate_image(detection, association_config)
                t4 = time.perf_counter()
                violation = assess_image(association, violation_config)
                t5 = time.perf_counter()
                alert_events = list(tracker.expire(frame_index, timestamp_seconds))
                frame_result = _build_frame_payloads(
                    association=association,
                    violation=violation,
                    tracker=tracker,
                    temporal_config=temporal_config,
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    width=int(width),
                    height=int(height),
                    processed_index=processed,
                    alert_events=alert_events,
                )
                t6 = time.perf_counter()
                annotated = draw_frame_annotation(frame, frame_result, video_path.name, metadata.fps)
                t7 = time.perf_counter()
                if writer is None:
                    writer = open_video_writer(
                        annotated_path,
                        fps=metadata.fps / video_config.frame_skip,
                        width=int(annotated.shape[1]),
                        height=int(annotated.shape[0]),
                    )
                writer.write(annotated)
                t8 = time.perf_counter()

                row = {
                    "video": video_path.stem,
                    "frame_index": frame_index,
                    "width": int(width),
                    "height": int(height),
                    "read_ms": (t1 - t0) * 1000.0,
                    "resize_ms": (t2 - t1) * 1000.0,
                    "detect_ms": (t3 - t2) * 1000.0,
                    "associate_ms": (t4 - t3) * 1000.0,
                    "violation_ms": (t5 - t4) * 1000.0,
                    "temporal_ms": (t6 - t5) * 1000.0,
                    "visualize_ms": (t7 - t6) * 1000.0,
                    "write_ms": (t8 - t7) * 1000.0,
                    "total_ms": (t8 - t0) * 1000.0,
                }
                row["other_ms"] = row["total_ms"] - sum(
                    row[key]
                    for key in (
                        "read_ms",
                        "resize_ms",
                        "detect_ms",
                        "associate_ms",
                        "violation_ms",
                        "temporal_ms",
                        "visualize_ms",
                        "write_ms",
                    )
                )
                rows.append(row)
                processed += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        tracker.finalize(reason="video_end")
        wall_seconds = time.perf_counter() - started_at
        video_rows.append(
            {
                "video": video_path.stem,
                "source_frames": metadata.frame_count,
                "processed_frames": processed,
                "wall_seconds": wall_seconds,
                "processing_fps": processed / wall_seconds if wall_seconds else 0.0,
                "average_frame_ms": 1000.0 * wall_seconds / processed if processed else 0.0,
                "input_width": metadata.width,
                "input_height": metadata.height,
            }
        )
        totals.append(video_rows[-1])
        log(f"Staged {video_path.stem}: {processed} frames in {wall_seconds:.2f}s")

    stage_fields = ["video", "frame_index", "width", "height", "read_ms", "resize_ms", "detect_ms", "associate_ms", "violation_ms", "temporal_ms", "visualize_ms", "write_ms", "total_ms", "other_ms"]
    write_csv(OUT / "stage_timings.csv", rows, stage_fields)
    for video in {row["video"] for row in rows}:
        video_stage_rows = [row for row in rows if row["video"] == video]
        for key in ("read_ms", "resize_ms", "detect_ms", "associate_ms", "violation_ms", "temporal_ms", "visualize_ms", "write_ms", "total_ms", "other_ms"):
            video_rows[[row["video"] for row in video_rows].index(video)][f"mean_{key}"] = float(np.mean([row[key] for row in video_stage_rows]))
    write_csv(
        OUT / "video_stage_summary.csv",
        video_rows,
        [
            "video",
            "source_frames",
            "processed_frames",
            "wall_seconds",
            "processing_fps",
            "average_frame_ms",
            "input_width",
            "input_height",
            "mean_read_ms",
            "mean_resize_ms",
            "mean_detect_ms",
            "mean_associate_ms",
            "mean_violation_ms",
            "mean_temporal_ms",
            "mean_visualize_ms",
            "mean_write_ms",
            "mean_total_ms",
            "mean_other_ms",
        ],
    )
    total_frames = sum(row["processed_frames"] for row in totals)
    total_wall = sum(row["wall_seconds"] for row in totals)
    aggregate = {
        "videos": len(totals),
        "processed_frames": total_frames,
        "wall_seconds": total_wall,
        "processing_fps": total_frames / total_wall if total_wall else 0.0,
        "average_frame_ms": 1000.0 * total_wall / total_frames if total_frames else 0.0,
        "per_video": video_rows,
    }
    return rows, video_rows, aggregate


def phase6_rerun(detector: CombinedDetector, sampler: GpuSampler, warmup_frame) -> dict:
    rerun_dir = OUT / "phase6_rerun"
    if rerun_dir.exists():
        import shutil

        shutil.rmtree(rerun_dir)
    rerun_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "phase6_video_tracking.py"),
        "--output-dir",
        str(rerun_dir),
    ]
    sampler.set_phase("rerun_warmup")
    warm_started = time.perf_counter()
    warm_frames = 0
    while time.perf_counter() - warm_started < 5.0:
        detector.detect_frame(warmup_frame, image_path="<rerun-warmup>")
        cuda_sync()
        warm_frames += 1
    detector.reset_tracker()
    rerun_warmup = {
        "seconds": time.perf_counter() - warm_started,
        "frames": warm_frames,
        "gpu_after": gpu_query(),
    }
    sampler.set_phase("phase6_rerun")
    started = time.perf_counter()
    completed = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    elapsed = time.perf_counter() - started
    (rerun_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8", errors="ignore")
    (rerun_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8", errors="ignore")
    payload = {
        "command": cmd,
        "returncode": completed.returncode,
        "wall_seconds": elapsed,
        "warmup": rerun_warmup,
        "stdout_tail": "\n".join(completed.stdout.splitlines()[-30:]),
        "stderr_tail": "\n".join(completed.stderr.splitlines()[-20:]),
    }
    summary_path = rerun_dir / "summary.csv"
    metadata_path = rerun_dir / "run_metadata.json"
    if summary_path.is_file():
        with open(summary_path, "r", encoding="utf-8-sig") as handle:
            payload["summary"] = list(csv.DictReader(handle))
    if metadata_path.is_file():
        payload["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
    return payload


def load_original_phase6() -> dict:
    if not PHASE6_METADATA.is_file():
        return {}
    payload = json.loads(PHASE6_METADATA.read_text(encoding="utf-8"))
    return {
        "totals": payload.get("totals", {}),
        "model_load_seconds": payload.get("model_load_seconds"),
        "videos": payload.get("videos", []),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log("Starting Phase 7 performance measurement")
    env_start = environment()
    sampler = GpuSampler(interval=0.5)
    sampler.start()
    detector = CombinedDetector(DetectionConfig(device="auto"))
    log(f"Detector device: {detector.device}")

    sampler.set_phase("warmup")
    warmup_frame = read_val_frames(1, IMGSZ)[0]
    warmup_started = time.perf_counter()
    warmup_frames = 0
    while time.perf_counter() - warmup_started < 12.0:
        detector.detect_frame(warmup_frame, image_path="<warmup>")
        cuda_sync()
        warmup_frames += 1
    warmup_seconds = time.perf_counter() - warmup_started
    detector.reset_tracker()
    warmup = {
        "seconds": warmup_seconds,
        "frames": warmup_frames,
        "fps": warmup_frames / warmup_seconds if warmup_seconds else 0.0,
        "gpu_after": gpu_query(),
    }
    log(f"Warmup: {warmup_frames} frames in {warmup_seconds:.2f}s")

    benchmark = microbenchmark(detector, sampler)
    log(
        "Microbenchmark: "
        f"person={benchmark['person_batch']} ms/image, "
        f"ppe={benchmark['ppe_batch']} ms/image, "
        f"both={benchmark['both_batch']} ms/image"
    )

    rows, video_rows, aggregate = stage_benchmark(detector, sampler)
    log(f"Stage aggregate: {aggregate['processing_fps']:.2f} fps, {aggregate['average_frame_ms']:.1f} ms/frame")

    rerun = phase6_rerun(detector, sampler, warmup_frame)
    log(f"Phase 6 rerun return code: {rerun['returncode']}")

    time.sleep(1.0)
    sampler.stop()
    env_end = environment()
    write_csv(
        OUT / "gpu_clock_samples.csv",
        sampler.samples,
        ["timestamp_utc", "phase", "name", "sm_mhz", "graphics_mhz", "max_sm_mhz", "power_w", "power_limit", "util_pct", "temp_c", "pstate", "error"],
    )
    sample_summary = summarize_samples(sampler.samples)
    original = load_original_phase6()
    write_csv(
        OUT / "microbenchmark.csv",
        [
            {"test": "person_batch_8", **summary(benchmark["person_batch"], count=5)},
            {"test": "ppe_batch_8", **summary(benchmark["ppe_batch"], count=5)},
            {"test": "both_batch_8", **summary(benchmark["both_batch"], count=5)},
            {"test": "detect_frame_single", **benchmark["detect_frame_single"]},
            {"test": "detect_tracked_frame_single", **benchmark["detect_tracked_frame_single"]},
        ],
        ["test", "runs", "mean_ms", "median_ms", "p95_ms", "min_ms", "max_ms"],
    )
    payload = {
        "created_utc": now_utc(),
        "environment_start": env_start,
        "environment_end": env_end,
        "warmup": warmup,
        "gpu_clock_summary": sample_summary,
        "microbenchmark": benchmark,
        "stage_aggregate": aggregate,
        "stage_videos": video_rows,
        "phase6_rerun": rerun,
        "original_phase6": original,
        "notes": [
            "The GPU clock and power state are measured rather than assumed.",
            "Stage timing includes decode, resize, person tracking, PPE inference, association, violation inference, temporal update, drawing, and video encoding.",
            "Video-stage timing excludes model loading because one detector instance is reused.",
            "All videos are simulated Phase 6 inputs derived from validation stills.",
            "Throughput is not a real-time or deployment guarantee.",
        ],
    }
    write_json(OUT / "performance_summary.json", payload)
    log("Wrote performance_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
