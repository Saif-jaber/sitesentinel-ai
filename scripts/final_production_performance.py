from __future__ import annotations

import json
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.config import build_configs
from src.detection import CombinedDetector
from src.video.pipeline import process_video
from src.video.types import VideoConfig

VIDEO = PROJECT_ROOT / "datasets" / "independent_testing" / "vid2.mp4"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_performance"


class ResourceSampler(threading.Thread):
    def __init__(self, interval: float = 0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        process = psutil.Process()
        while not self._stop_event.is_set():
            self.samples.append(
                {
                    "rss_mb": process.memory_info().rss / (1024 * 1024),
                }
            )
            self._stop_event.wait(self.interval)

    def stop(self) -> dict:
        self._stop_event.set()
        self.join(timeout=5)
        rss = [sample["rss_mb"] for sample in self.samples]
        return {
            "samples": len(self.samples),
            "rss_peak_mb": max(rss) if rss else None,
            "rss_median_mb": statistics.median(rss) if rss else None,
        }


def run_once(detector, run_index: int) -> dict:
    output_dir = OUTPUT_DIR / f"vid2_run_{run_index}"
    sampler = ResourceSampler()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sampler.start()
    started = time.perf_counter()
    result = process_video(
        VIDEO,
        output_dir,
        detection_config=detector.config,
        video_config=VideoConfig(
            tracker="bytetrack.yaml",
            frame_skip=1,
            max_processed_frames=0,
            resize_width=0,
            save_annotated=True,
            save_frames_json=False,
        ),
        detector=detector,
        output_name=f"vid2_run_{run_index}",
        write_outputs=True,
    )
    wall = time.perf_counter() - started
    resources = sampler.stop()
    if torch.cuda.is_available():
        resources["gpu_reserved_peak_mb"] = (
            torch.cuda.max_memory_reserved() / (1024 * 1024)
        )
        resources["gpu_allocated_peak_mb"] = max(
            resources.get("gpu_allocated_peak_mb") or 0.0,
            torch.cuda.max_memory_allocated() / (1024 * 1024),
        )
    return {
        "run": run_index,
        "video": str(VIDEO),
        "processed_frames": result.processed_frames,
        "wall_seconds": wall,
        "processing_fps": result.performance["processing_fps"],
        "average_frame_ms": result.performance["average_frame_ms"],
        "tracks": len(result.track_summaries),
        "alerts": len(result.alerts),
        "annotated_path": result.annotated_path,
        "person_imgsz": result.configuration["detection"]["person_imgsz"],
        "ppe_imgsz": result.configuration["detection"]["ppe_imgsz"],
        "resources": resources,
        "errors": result.errors,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detection, association, violation, temporal, video = build_configs("production")
    torch.cuda.init() if torch.cuda.is_available() else None
    load_started = time.perf_counter()
    detector = CombinedDetector(detection)
    model_load_seconds = time.perf_counter() - load_started
    runs = [run_once(detector, 1), run_once(detector, 2)]
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        },
        "configuration": {
            "person_model": str(detection.person_model),
            "ppe_model": str(detection.ppe_model),
            "person_imgsz": detection.person_imgsz,
            "ppe_imgsz": detection.ppe_imgsz,
            "person_conf": detection.person_conf,
            "ppe_conf": detection.ppe_conf,
            "tracker": video.tracker,
        },
        "model_load_seconds": model_load_seconds,
        "runs": runs,
    }
    (OUTPUT_DIR / "production_960_vid2.json").write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
