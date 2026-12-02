from __future__ import annotations

import csv
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase9_robustness import (
    COCO_PERSON_CLASS_ID,
    extract_boxes,
    greedy_nms,
    tile_windows,
)
from src.detection import Detection
from src.experimental.person_recovery import (
    PersonRecoveryConfig,
    deduplicate_person_candidates,
    merge_recovered_persons,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_person_evaluation" / "latency"
VAL_HARD = PROJECT_ROOT / "datasets" / "construction_person_clean_v2_core" / "images" / "val_hard"
BASELINE = PROJECT_ROOT / "yolov8n.pt"
V2 = PROJECT_ROOT / "runs" / "construction_person" / "yolov8n_person_v2_corehardval" / "weights" / "best.pt"
PPE = PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe" / "weights" / "best.pt"
IMAGES = 16
BATCH = 8
WARMUP = 10
ROUNDS = 3
REPEATS = 20
SEED = 42
RECOVERY_CONFIG = PersonRecoveryConfig()


def gpu_sample() -> dict:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,power.draw,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 5:
            return {
                "name": parts[0],
                "clock_sm_mhz": parts[1],
                "power_draw_w": parts[2],
                "utilization_gpu_pct": parts[3],
                "temperature_c": parts[4],
            }
    except Exception:
        pass
    return {}


def load_images() -> list:
    paths = sorted(
        path
        for path in VAL_HARD.glob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )[:IMAGES]
    if len(paths) != IMAGES:
        raise RuntimeError(f"Expected {IMAGES} images in {VAL_HARD}, found {len(paths)}")
    images = [cv2.imread(str(path)) for path in paths]
    if any(image is None for image in images):
        raise RuntimeError(f"Could not load benchmark images from {VAL_HARD}")
    return images


def predict(model: YOLO, images: list, imgsz: int) -> None:
    model.predict(
        source=images,
        imgsz=imgsz,
        device=0,
        conf=0.001,
        iou=0.7,
        max_det=300,
        classes=[0],
        batch=BATCH,
        verbose=False,
    )


def person_ppe(model: YOLO, ppe_model: YOLO, images: list, imgsz: int) -> None:
    model.predict(
        source=images,
        imgsz=imgsz,
        device=0,
        conf=0.35,
        iou=0.7,
        max_det=300,
        classes=[0],
        batch=BATCH,
        verbose=False,
    )
    ppe_model.predict(
        source=images,
        imgsz=imgsz,
        device=0,
        conf=0.25,
        iou=0.7,
        max_det=300,
        classes=[0, 1, 2],
        batch=BATCH,
        verbose=False,
    )


def full_detections(model: YOLO, image, imgsz: int) -> list[Detection]:
    height, width = image.shape[:2]
    results = model.predict(
        source=image,
        imgsz=imgsz,
        device=0,
        conf=0.35,
        iou=0.7,
        max_det=300,
        classes=[0],
        verbose=False,
    )
    if not results:
        return []
    return extract_boxes(
        results[0],
        "person_coco",
        {COCO_PERSON_CLASS_ID: "person"},
        width=width,
        height=height,
    )


def tile_batch(model: YOLO, images: list, imgsz: int, conf: float) -> list[list[Detection]]:
    tiles = []
    meta = []
    for image_index, image in enumerate(images):
        height, width = image.shape[:2]
        for x1, y1, x2, y2, _source in tile_windows(width, height, grid=2, overlap=0.10):
            tile = image[y1:y2, x1:x2]
            if tile.size == 0:
                continue
            tiles.append(tile)
            meta.append((image_index, x1, y1, width, height))
    results = model.predict(
        source=tiles,
        imgsz=imgsz,
        device=0,
        conf=conf,
        iou=0.7,
        max_det=300,
        classes=[0],
        batch=BATCH,
        verbose=False,
    )
    per_image: list[list[Detection]] = [[] for _ in images]
    for result, (image_index, x1, y1, width, height) in zip(results, meta):
        per_image[image_index].extend(
            extract_boxes(
                result,
                "person_coco",
                {COCO_PERSON_CLASS_ID: "person"},
                width=width,
                height=height,
                offset_x=float(x1),
                offset_y=float(y1),
            )
        )
    return per_image


def tiled_pipeline(model: YOLO, images: list, hybrid: bool) -> None:
    tile_conf = 0.20 if hybrid else 0.35
    tile_detections = tile_batch(model, images, 640, tile_conf)
    anchors = [full_detections(model, image, 640) for image in images] if hybrid else None
    for index, image in enumerate(images):
        height, width = image.shape[:2]
        merged = greedy_nms(tile_detections[index], iou_threshold=0.50)
        deduplicated = deduplicate_person_candidates(merged, RECOVERY_CONFIG)
        if hybrid:
            merge_recovered_persons(
                anchors[index],
                deduplicated,
                width,
                height,
                RECOVERY_CONFIG,
            )


def measure(label: str, fn, warmup: int, rounds: int, repeats: int) -> list[dict]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    records = []
    for round_index in range(1, rounds + 1):
        values = []
        before = gpu_sample()
        for _ in range(repeats):
            torch.cuda.synchronize()
            started = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            values.append((time.perf_counter() - started) * 1000.0 / IMAGES)
        after = gpu_sample()
        records.append(
            {
                "label": label,
                "round": round_index,
                "repeats": repeats,
                "images_per_call": IMAGES,
                "ms_per_image_mean": statistics.mean(values),
                "ms_per_image_median": statistics.median(values),
                "ms_per_image_std": statistics.pstdev(values),
                "ms_per_image_min": min(values),
                "ms_per_image_max": max(values),
                "gpu_before": before,
                "gpu_after": after,
            }
        )
        print(f"{label} round {round_index}: {statistics.median(values):.3f} ms/image", flush=True)
    return records


def main() -> None:
    random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    torch.cuda.synchronize()
    images = load_images()
    baseline = YOLO(str(BASELINE))
    v2 = YOLO(str(V2))
    ppe = YOLO(str(PPE))
    records = []
    for size in (640, 960, 1280):
        records.extend(measure(f"baseline_person_{size}", lambda size=size: predict(baseline, images, size), WARMUP, ROUNDS, REPEATS))
        records.extend(measure(f"v2_person_{size}", lambda size=size: predict(v2, images, size), WARMUP, ROUNDS, REPEATS))
    for size in (640, 960):
        records.extend(
            measure(
                f"baseline_person_ppe_{size}",
                lambda size=size: person_ppe(baseline, ppe, images, size),
                WARMUP,
                ROUNDS,
                REPEATS,
            )
        )
    records.extend(
        measure("baseline_tile640", lambda: tiled_pipeline(baseline, images, False), 3, ROUNDS, 10)
    )
    records.extend(
        measure("baseline_hybrid640", lambda: tiled_pipeline(baseline, images, True), 3, ROUNDS, 10)
    )
    summary = {}
    for record in records:
        summary.setdefault(record["label"], []).append(record["ms_per_image_mean"])
    summary = {
        label: {
            "round_means_ms_per_image": values,
            "median_round_mean_ms_per_image": statistics.median(values),
            "mean_round_mean_ms_per_image": statistics.mean(values),
        }
        for label, values in summary.items()
    }
    payload = {
        "settings": {
            "images": IMAGES,
            "batch": BATCH,
            "warmup": WARMUP,
            "rounds": ROUNDS,
            "repeats": REPEATS,
            "seed": SEED,
            "torch": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "summary": summary,
        "records": records,
    }
    (OUTPUT_DIR / "latency_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (OUTPUT_DIR / "latency_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
