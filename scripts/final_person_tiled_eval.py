from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.final_person_resolution_eval import (
    MODELS,
    SPLITS,
    gt_groups,
    load_ground_truth,
    match_image,
)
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

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_person_evaluation" / "tiled"
SPLIT = "val_hard"
IMAGE_SIZE = 640
PERSON_CONF = 0.35
RECOVERY_CONF = 0.20
NMS_IOU = 0.70
TILE_NMS_IOU = 0.50
TILE_GRID = 2
TILE_OVERLAP = 0.10
EVAL_THRESHOLDS = (0.35, 0.20)
RECOVERY_CONFIG = PersonRecoveryConfig()


def predict_full(model: YOLO, image, conf: float) -> list[Detection]:
    height, width = image.shape[:2]
    results = model.predict(
        source=image,
        classes=[COCO_PERSON_CLASS_ID],
        conf=conf,
        iou=NMS_IOU,
        imgsz=IMAGE_SIZE,
        device=0,
        max_det=300,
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


def predict_tiles(model: YOLO, image, conf: float) -> tuple[list[Detection], int, int]:
    height, width = image.shape[:2]
    windows = tile_windows(width, height, grid=TILE_GRID, overlap=TILE_OVERLAP)
    tiles = [image[y1:y2, x1:x2] for x1, y1, x2, y2, _ in windows]
    valid = [(tile, window) for tile, window in zip(tiles, windows) if tile.size > 0]
    if not valid:
        return [], 0, 0
    results = model.predict(
        source=[tile for tile, _ in valid],
        classes=[COCO_PERSON_CLASS_ID],
        conf=conf,
        iou=NMS_IOU,
        imgsz=IMAGE_SIZE,
        device=0,
        max_det=300,
        batch=len(valid),
        verbose=False,
    )
    raw: list[Detection] = []
    for result, (_, (x1, y1, _x2, _y2, _source)) in zip(results, valid):
        raw.extend(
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
    merged = greedy_nms(raw, iou_threshold=TILE_NMS_IOU)
    deduplicated = deduplicate_person_candidates(merged, RECOVERY_CONFIG)
    return deduplicated, len(raw), len(merged)


def detections_to_dicts(detections: list[Detection], threshold: float) -> list[dict]:
    return [
        {
            "x1": detection.x1,
            "y1": detection.y1,
            "x2": detection.x2,
            "y2": detection.y2,
        }
        for detection in detections
        if detection.confidence >= threshold
    ]


def evaluate(
    records: list[dict],
    detections_by_name: dict[str, list[Detection]],
    threshold: float,
) -> dict:
    totals = defaultdict(lambda: {"tp": 0, "fn": 0})
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_predictions = 0
    for record in records:
        detections = detections_by_name[str(record["path"])]
        predictions = detections_to_dicts(detections, threshold)
        match = match_image(record["boxes"], predictions)
        total_gt += len(record["boxes"])
        total_tp += match["tp"]
        total_fp += match["fp"]
        total_predictions += len(predictions)
        crowd_group = "crowded" if record["crowded"] else "not_crowded"
        for gt, matched in zip(record["boxes"], match["matched_gt"]):
            for group in (*gt_groups(gt), crowd_group):
                totals[group]["tp" if matched else "fn"] += 1
    groups = {}
    for group, values in totals.items():
        denominator = values["tp"] + values["fn"]
        groups[group] = {
            "tp": values["tp"],
            "fn": values["fn"],
            "gt": denominator,
            "recall": values["tp"] / denominator if denominator else None,
        }
    return {
        "threshold": threshold,
        "images": len(records),
        "ground_truth_boxes": total_gt,
        "predictions": total_predictions,
        "tp": total_tp,
        "fp": total_fp,
        "precision": total_tp / total_predictions if total_predictions else None,
        "recall": total_tp / total_gt if total_gt else None,
        "groups": groups,
    }


def run_model(model_label: str, records: list[dict]) -> tuple[list[dict], dict]:
    model = YOLO(str(MODELS[model_label]))
    stats = defaultdict(int)
    detections: dict[str, dict[str, list[Detection]]] = defaultdict(dict)
    started = time.perf_counter()
    for index, record in enumerate(records):
        if index == 20:
            break
        image = cv2.imread(str(record["path"]))
        if image is None:
            raise RuntimeError(f"Could not read {record['path']}")
        predict_full(model, image, PERSON_CONF)
        predict_tiles(model, image, PERSON_CONF)
        predict_tiles(model, image, RECOVERY_CONF)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for index, record in enumerate(records):
        image = cv2.imread(str(record["path"]))
        if image is None:
            raise RuntimeError(f"Could not read {record['path']}")
        height, width = image.shape[:2]
        anchors = predict_full(model, image, PERSON_CONF)
        tiles_035, raw_035, merged_035 = predict_tiles(model, image, PERSON_CONF)
        tiles_020, raw_020, merged_020 = predict_tiles(model, image, RECOVERY_CONF)
        hybrid = merge_recovered_persons(
            anchors,
            tiles_020,
            width,
            height,
            RECOVERY_CONFIG,
        )
        stats["full_predictions"] += len(anchors)
        stats["tile_raw_035"] += raw_035
        stats["tile_merged_035"] += merged_035
        stats["tile_final_035"] += len(tiles_035)
        stats["tile_raw_020"] += raw_020
        stats["tile_merged_020"] += merged_020
        stats["tile_final_020"] += len(tiles_020)
        stats["tile_duplicates_suppressed_035"] += max(0, merged_035 - len(tiles_035))
        stats["tile_duplicates_suppressed_020"] += max(0, merged_020 - len(tiles_020))
        stats["hybrid_recovered"] += max(0, len(hybrid) - len(anchors))
        detections[str(record["path"])]["full640"] = anchors
        detections[str(record["path"])]["tile640"] = tiles_035
        detections[str(record["path"])]["hybrid640"] = hybrid
        if index % 100 == 0:
            print(f"{model_label}: {index}/{len(records)}", flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    rows = []
    for mode in ("full640", "tile640", "hybrid640"):
        mode_detections = {
            path: values[mode] for path, values in detections.items()
        }
        thresholds = (
            (PERSON_CONF,)
            if mode in {"full640", "tile640"}
            else EVAL_THRESHOLDS
        )
        for threshold in thresholds:
            result = evaluate(records, mode_detections, threshold)
            row = {
                "model": model_label,
                "mode": mode,
                "threshold": threshold,
                **{key: result[key] for key in (
                    "images",
                    "ground_truth_boxes",
                    "predictions",
                    "tp",
                    "fp",
                    "precision",
                    "recall",
                )},
                "recall_small_area": result["groups"].get("area_small", {}).get("recall"),
                "recall_medium_area": result["groups"].get("area_medium", {}).get("recall"),
                "recall_large_area": result["groups"].get("area_large", {}).get("recall"),
                "recall_height_lt32": result["groups"].get("height_lt32", {}).get("recall"),
                "recall_height_32_96": result["groups"].get("height_32_96", {}).get("recall"),
                "recall_height_ge96": result["groups"].get("height_ge96", {}).get("recall"),
                "recall_truncated": result["groups"].get("truncated", {}).get("recall"),
                "recall_crowded": result["groups"].get("crowded", {}).get("recall"),
                "seconds": None,
                "images_per_second": None,
                **{key: stats[key] for key in (
                    "full_predictions",
                    "tile_raw_035",
                    "tile_merged_035",
                    "tile_final_035",
                    "tile_raw_020",
                    "tile_merged_020",
                    "tile_final_020",
                    "tile_duplicates_suppressed_035",
                    "tile_duplicates_suppressed_020",
                    "hybrid_recovered",
                )},
            }
            rows.append(row)
    summary = {
        "model": model_label,
        "split": SPLIT,
        "images": len(records),
        "seconds": seconds,
        "images_per_second": len(records) / seconds if seconds > 0 else None,
        "stats": dict(stats),
        "settings": {
            "image_size": IMAGE_SIZE,
            "person_conf": PERSON_CONF,
            "recovery_conf": RECOVERY_CONF,
            "nms_iou": NMS_IOU,
            "tile_nms_iou": TILE_NMS_IOU,
            "tile_grid": TILE_GRID,
            "tile_overlap": TILE_OVERLAP,
            "eval_thresholds": list(EVAL_THRESHOLDS),
        },
    }
    del model
    return rows, summary


def fmt(value, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_report(rows: list[dict], summaries: list[dict], output_dir: Path) -> None:
    headers = [
        "Model",
        "Mode",
        "Conf",
        "P",
        "R",
        "Small recall",
        "Medium recall",
        "Height<32",
        "Height 32-96",
        "Truncated",
        "Predictions",
        "Images/s",
    ]
    lines = [
        "# Tiled Person Evaluation",
        "",
        f"Created: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Evaluation on `val_hard` only. `full640` is the production-style full-frame "
        "baseline. `tile640` uses 2x2 overlapping 640 tiles, global NMS, and the "
        "experimental pre-track duplicate guard. `hybrid640` keeps full-frame "
        "anchors and adds tiled candidates at confidence 0.20 that pass the guard "
        "and do not overlap anchors. `test_frozen` was not used.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        values = [
            row["model"],
            row["mode"],
            fmt(row["threshold"], 2),
            fmt(row["precision"]),
            fmt(row["recall"]),
            fmt(row["recall_small_area"]),
            fmt(row["recall_medium_area"]),
            fmt(row["recall_height_lt32"]),
            fmt(row["recall_height_32_96"]),
            fmt(row["recall_truncated"]),
            str(row["predictions"]),
            fmt(row["images_per_second"], 2),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Candidate volume",
            "",
            "| Model | Raw tile 0.35 | Merged tile 0.35 | Duplicates suppressed 0.35 | Raw tile 0.20 | Merged tile 0.20 | Duplicates suppressed 0.20 | Hybrid recovered |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        stats = summary["stats"]
        lines.append(
            "| "
            + " | ".join(
                [
                    summary["model"],
                    str(stats.get("tile_raw_035", 0)),
                    str(stats.get("tile_merged_035", 0)),
                    str(stats.get("tile_duplicates_suppressed_035", 0)),
                    str(stats.get("tile_raw_020", 0)),
                    str(stats.get("tile_merged_020", 0)),
                    str(stats.get("tile_duplicates_suppressed_020", 0)),
                    str(stats.get("hybrid_recovered", 0)),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- Operational precision and recall use IoU 0.50 matching at the stated "
            "confidence threshold, not official mAP.",
            "- The 0.20 rows include recovery candidates below the production "
            "confidence gate; they are review candidates, not confirmed detections.",
            "- The duplicate guard thresholds are heuristics and are not validated "
            "accuracy parameters.",
            "- `val_hard` has no ground-truth boxes in the crowded group, so crowded "
            "recall is empty.",
            "- Runtime is load-sensitive; use relative within-run values only.",
            "",
        ]
    )
    (output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_ground_truth(SPLITS[SPLIT]["images"])
    all_rows = []
    summaries = []
    for model_label in MODELS:
        print(f"Running tiled evaluation for {model_label}", flush=True)
        rows, summary = run_model(model_label, records)
        all_rows.extend(rows)
        summaries.append(summary)
    fields = list(all_rows[0].keys())
    with (OUTPUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps({"rows": all_rows, "summaries": summaries}, indent=2),
        encoding="utf-8",
    )
    write_report(all_rows, summaries, OUTPUT_DIR)
    print(json.dumps(all_rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
