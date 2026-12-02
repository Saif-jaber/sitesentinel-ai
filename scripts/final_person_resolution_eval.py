from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "datasets" / "construction_person_clean_v2_core"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_person_evaluation"
RUNS_DIR = OUTPUT_DIR / "runs"
MODELS = {
    "baseline_yolov8n": PROJECT_ROOT / "yolov8n.pt",
    "v2_corehardval": (
        PROJECT_ROOT
        / "runs"
        / "construction_person"
        / "yolov8n_person_v2_corehardval"
        / "weights"
        / "best.pt"
    ),
}
SPLITS = {
    "val_hard": {
        "data": DATA_ROOT / "data_hardval.yaml",
        "images": DATA_ROOT / "images" / "val_hard",
    },
    "val_original": {
        "data": DATA_ROOT / "data_original_val.yaml",
        "images": DATA_ROOT / "images" / "val_original",
    },
}
IMAGE_SIZES = (640, 960, 1280)
VAL_CONF = 0.001
PRODUCTION_CONF = 0.35
MATCH_IOU = 0.50
NMS_IOU = 0.70
MAX_DET = 300
SMALL_AREA = 32.0 * 32.0
MEDIUM_AREA = 96.0 * 96.0
CROWDED_GT = 10


def batch_for(imgsz: int) -> int:
    return 8 if imgsz >= 1280 else 16


def predict_batch_for(imgsz: int) -> int:
    return 2 if imgsz >= 1280 else 4


def image_paths(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )


def label_path(images_dir: Path, image_path: Path) -> Path:
    return images_dir.parents[1] / "labels" / images_dir.name / f"{image_path.stem}.txt"


def load_ground_truth(images_dir: Path) -> list[dict]:
    records = []
    for path in image_paths(images_dir):
        labels = label_path(images_dir, path)
        with Image.open(path) as image:
            width, height = image.size
        boxes = []
        if labels.exists():
            for line in labels.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_id = int(float(parts[0]))
                xc, yc, bw, bh = (float(value) for value in parts[1:5])
                x1 = max(0.0, (xc - bw / 2.0) * width)
                y1 = max(0.0, (yc - bh / 2.0) * height)
                x2 = min(float(width), (xc + bw / 2.0) * width)
                y2 = min(float(height), (yc + bh / 2.0) * height)
                box_width = max(0.0, x2 - x1)
                box_height = max(0.0, y2 - y1)
                area = box_width * box_height
                boxes.append(
                    {
                        "class_id": class_id,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "area": area,
                        "height": box_height,
                        "truncated": (
                            x1 <= 1.0
                            or y1 <= 1.0
                            or x2 >= width - 1.0
                            or y2 >= height - 1.0
                        ),
                    }
                )
        records.append(
            {
                "path": path,
                "width": width,
                "height": height,
                "boxes": boxes,
                "crowded": len(boxes) >= CROWDED_GT,
            }
        )
    return records


def box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0.0 else 0.0


def gt_groups(box: dict) -> tuple[str, ...]:
    groups = ["all"]
    if box["area"] < SMALL_AREA:
        groups.append("area_small")
    elif box["area"] < MEDIUM_AREA:
        groups.append("area_medium")
    else:
        groups.append("area_large")
    if box["height"] < 32.0:
        groups.append("height_lt32")
    elif box["height"] < 96.0:
        groups.append("height_32_96")
    else:
        groups.append("height_ge96")
    groups.append("truncated" if box["truncated"] else "not_truncated")
    return tuple(groups)


def match_image(gt_boxes: list[dict], predictions: list[dict]) -> dict:
    used = [False] * len(predictions)
    matched_gt = [False] * len(gt_boxes)
    for gt_index, gt in enumerate(gt_boxes):
        best_index = -1
        best_iou = 0.0
        for pred_index, pred in enumerate(predictions):
            if used[pred_index]:
                continue
            iou = box_iou(
                [gt["x1"], gt["y1"], gt["x2"], gt["y2"]],
                [pred["x1"], pred["y1"], pred["x2"], pred["y2"]],
            )
            if iou > best_iou:
                best_iou = iou
                best_index = pred_index
        if best_index >= 0 and best_iou >= MATCH_IOU:
            used[best_index] = True
            matched_gt[gt_index] = True
    return {
        "matched_gt": matched_gt,
        "used_predictions": used,
        "tp": sum(matched_gt),
        "fn": len(gt_boxes) - sum(matched_gt),
        "fp": len(predictions) - sum(used),
    }


def evaluate_predictions(
    model: YOLO,
    images_dir: Path,
    imgsz: int,
    records: list[dict],
) -> dict:
    totals = defaultdict(lambda: {"tp": 0, "fn": 0})
    images_with_gt = 0
    images_with_tp = 0
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_predictions = 0
    batch = predict_batch_for(imgsz)
    started = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    results = model.predict(
        source=str(images_dir),
        imgsz=imgsz,
        conf=PRODUCTION_CONF,
        iou=NMS_IOU,
        max_det=MAX_DET,
        classes=[0],
        device=0,
        batch=batch,
        verbose=False,
        stream=False,
    )
    if len(results) != len(records):
        raise RuntimeError(
            f"Prediction count mismatch for {images_dir}: "
            f"results={len(results)}, records={len(records)}"
        )
    for record, result in zip(records, results):
        boxes = getattr(result, "boxes", None)
        predictions = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            for coordinates in xyxy:
                predictions.append(
                    {
                        "x1": float(coordinates[0]),
                        "y1": float(coordinates[1]),
                        "x2": float(coordinates[2]),
                        "y2": float(coordinates[3]),
                    }
                )
        match = match_image(record["boxes"], predictions)
        total_gt += len(record["boxes"])
        total_tp += match["tp"]
        total_fp += match["fp"]
        total_predictions += len(predictions)
        if record["boxes"]:
            images_with_gt += 1
            if match["tp"] > 0:
                images_with_tp += 1
        crowd_group = "crowded" if record["crowded"] else "not_crowded"
        for gt, matched in zip(record["boxes"], match["matched_gt"]):
            for group in (*gt_groups(gt), crowd_group):
                totals[group]["tp" if matched else "fn"] += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    rows = {}
    for group, values in totals.items():
        denominator = values["tp"] + values["fn"]
        rows[group] = {
            "tp": values["tp"],
            "fn": values["fn"],
            "gt": denominator,
            "recall": values["tp"] / denominator if denominator else None,
        }
    return {
        "settings": {
            "imgsz": imgsz,
            "batch": batch,
            "conf": PRODUCTION_CONF,
            "iou": NMS_IOU,
            "max_det": MAX_DET,
            "match_iou": MATCH_IOU,
            "crowded_gt": CROWDED_GT,
            "small_area_px": SMALL_AREA,
            "medium_area_px": MEDIUM_AREA,
        },
        "images": len(records),
        "images_with_gt": images_with_gt,
        "images_with_at_least_one_tp": images_with_tp,
        "predictions": total_predictions,
        "tp": total_tp,
        "fp": total_fp,
        "precision": total_tp / total_predictions if total_predictions else None,
        "recall": total_tp / total_gt if total_gt else None,
        "ground_truth_boxes": total_gt,
        "groups": rows,
        "elapsed_seconds": elapsed,
        "predictions_per_second": len(records) / elapsed if elapsed > 0 else None,
    }


def run_dir_for(model_label: str, split: str, imgsz: int) -> Path:
    return RUNS_DIR / f"{model_label}_{split}_{imgsz}"


def run_validation_worker(model_label: str, split: str, imgsz: int) -> dict:
    weights = MODELS[model_label]
    batch = batch_for(imgsz)
    run_dir = run_dir_for(model_label, split, imgsz)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    validation = model.val(
        data=str(SPLITS[split]["data"]),
        split="val",
        imgsz=imgsz,
        batch=batch,
        device=0,
        conf=VAL_CONF,
        iou=NMS_IOU,
        max_det=MAX_DET,
        classes=[0],
        plots=False,
        save_json=False,
        save_txt=False,
        save_conf=False,
        verbose=False,
        workers=4,
        project=str(run_dir),
        name="val",
        exist_ok=True,
    )
    torch.cuda.synchronize()
    validation_seconds = time.perf_counter() - started
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    payload = {
        "metrics": {key: float(value) for key, value in validation.results_dict.items()},
        "speed_ms_per_image": {
            key: float(value) for key, value in validation.speed.items()
        },
        "seconds": validation_seconds,
        "save_dir": str(validation.save_dir),
        "peak_vram_mb": peak_vram_mb,
    }
    (run_dir / "validation.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def run_operational_worker(model_label: str, split: str, imgsz: int) -> dict:
    weights = MODELS[model_label]
    run_dir = run_dir_for(model_label, split, imgsz)
    run_dir.mkdir(parents=True, exist_ok=True)
    records = load_ground_truth(SPLITS[split]["images"])
    model = YOLO(str(weights))
    torch.cuda.empty_cache()
    payload = evaluate_predictions(
        model,
        SPLITS[split]["images"],
        imgsz,
        records,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    (run_dir / "operational.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def combine_run(model_label: str, split: str, imgsz: int) -> dict:
    run_dir = run_dir_for(model_label, split, imgsz)
    validation_path = run_dir / "validation.json"
    operational_path = run_dir / "operational.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    operational = json.loads(operational_path.read_text(encoding="utf-8"))
    payload = {
        "model": model_label,
        "weights": str(MODELS[model_label]),
        "split": split,
        "imgsz": imgsz,
        "batch": batch_for(imgsz),
        "validation": {
            "metrics": validation["metrics"],
            "speed_ms_per_image": validation["speed_ms_per_image"],
            "seconds": validation["seconds"],
            "save_dir": validation["save_dir"],
        },
        "operational_conf_035": operational,
        "peak_vram_mb": validation["peak_vram_mb"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "result.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def ensure_run(model_label: str, split: str, imgsz: int) -> dict:
    run_dir = run_dir_for(model_label, split, imgsz)
    result_path = run_dir / "result.json"
    if result_path.exists():
        print(f"Skipping existing {run_dir.name}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "operational.json").exists():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "operational",
                "--model",
                model_label,
                "--split",
                split,
                "--imgsz",
                str(imgsz),
            ],
            check=True,
        )
    if not (run_dir / "validation.json").exists():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "validation",
                "--model",
                model_label,
                "--split",
                split,
                "--imgsz",
                str(imgsz),
            ],
            check=True,
        )
    return combine_run(model_label, split, imgsz)


def metric(payload: dict, key: str) -> float | None:
    return payload["validation"]["metrics"].get(key)


def group_recall(payload: dict, group: str) -> float | None:
    return payload["operational_conf_035"]["groups"].get(group, {}).get("recall")


def flatten(payload: dict) -> dict:
    return {
        "model": payload["model"],
        "split": payload["split"],
        "imgsz": payload["imgsz"],
        "precision": metric(payload, "metrics/precision(B)"),
        "recall": metric(payload, "metrics/recall(B)"),
        "mAP50": metric(payload, "metrics/mAP50(B)"),
        "mAP50-95": metric(payload, "metrics/mAP50-95(B)"),
        "precision_conf035": payload["operational_conf_035"]["precision"],
        "recall_conf035": payload["operational_conf_035"]["recall"],
        "recall_small_area": group_recall(payload, "area_small"),
        "recall_medium_area": group_recall(payload, "area_medium"),
        "recall_large_area": group_recall(payload, "area_large"),
        "recall_height_lt32": group_recall(payload, "height_lt32"),
        "recall_height_32_96": group_recall(payload, "height_32_96"),
        "recall_height_ge96": group_recall(payload, "height_ge96"),
        "recall_truncated": group_recall(payload, "truncated"),
        "recall_not_truncated": group_recall(payload, "not_truncated"),
        "recall_crowded": group_recall(payload, "crowded"),
        "recall_not_crowded": group_recall(payload, "not_crowded"),
        "validation_seconds": payload["validation"]["seconds"],
        "preprocess_ms": payload["validation"]["speed_ms_per_image"].get("preprocess"),
        "inference_ms": payload["validation"]["speed_ms_per_image"].get("inference"),
        "postprocess_ms": payload["validation"]["speed_ms_per_image"].get("postprocess"),
        "peak_vram_mb": payload["peak_vram_mb"],
        "predictions_per_second": payload["operational_conf_035"]["predictions_per_second"],
    }


def fmt(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict], output_dir: Path) -> None:
    fields = [
        "model",
        "split",
        "imgsz",
        "precision",
        "recall",
        "mAP50",
        "mAP50-95",
        "precision_conf035",
        "recall_conf035",
        "recall_small_area",
        "recall_height_lt32",
        "recall_truncated",
        "inference_ms",
        "peak_vram_mb",
    ]
    headers = [
        "Model",
        "Split",
        "imgsz",
        "P",
        "R",
        "mAP50",
        "mAP50-95",
        "P@0.35",
        "R@0.35",
        "Small recall",
        "Height<32 recall",
        "Truncated recall",
        "Inference ms",
        "Peak VRAM MB",
    ]
    lines = [
        "# Final Person Resolution Evaluation",
        "",
        f"Created: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Controlled evaluation of the production baseline and the v2 checkpoint at "
        "640, 960, and 1280 on `val_hard` and `val_original`. `test_frozen` was "
        "not used. `P@0.35` and `R@0.35` are operational matching metrics at the "
        "production confidence threshold and IoU 0.50; they are not replacements "
        "for Ultralytics mAP.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        values = []
        for field in fields:
            value = row[field]
            if field in {"model", "split"}:
                values.append(str(value))
            elif field == "imgsz":
                values.append(str(value))
            elif field in {"inference_ms", "peak_vram_mb"}:
                values.append(fmt(value, 1))
            else:
                values.append(fmt(value, 4))
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Delta versus baseline",
            "",
            "Positive values mean the v2 checkpoint is higher than the baseline.",
            "",
        ]
    )
    delta_headers = [
        "Split",
        "imgsz",
        "Δ mAP50",
        "Δ mAP50-95",
        "Δ R@0.35",
        "Δ small recall",
        "Δ height<32 recall",
        "Δ truncated recall",
        "Δ inference ms",
        "Δ peak VRAM MB",
    ]
    lines.extend(
        [
            "| " + " | ".join(delta_headers) + " |",
            "|" + "|".join("---" for _ in delta_headers) + "|",
        ]
    )
    index = {(row["model"], row["split"], row["imgsz"]): row for row in rows}
    for split in SPLITS:
        for imgsz in IMAGE_SIZES:
            baseline = index.get(("baseline_yolov8n", split, imgsz))
            candidate = index.get(("v2_corehardval", split, imgsz))
            if baseline is None or candidate is None:
                continue
            delta_fields = [
                ("mAP50", "mAP50"),
                ("mAP50-95", "mAP50-95"),
                ("recall_conf035", "recall_conf035"),
                ("recall_small_area", "recall_small_area"),
                ("recall_height_lt32", "recall_height_lt32"),
                ("recall_truncated", "recall_truncated"),
                ("inference_ms", "inference_ms"),
                ("peak_vram_mb", "peak_vram_mb"),
            ]
            deltas = []
            for _, field in delta_fields:
                left = candidate.get(field)
                right = baseline.get(field)
                deltas.append(
                    "" if left is None or right is None else fmt(left - right, 4)
                )
            lines.append(
                "| "
                + " | ".join([split, str(imgsz), *deltas])
                + " |"
            )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- Higher recall can reflect real small-person recovery or additional "
            "false positives; inspect per-group counts and visual evidence.",
            "- Operational recall at 0.35 is a fixed-threshold match metric, not "
            "an official mAP result.",
            "- `val_hard` is the primary hard-case split; `val_original` checks "
            "regression on the original distribution.",
            "- `test_frozen` remains untouched and was not used for model "
            "selection.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validation", "operational"))
    parser.add_argument("--model", choices=tuple(MODELS))
    parser.add_argument("--split", choices=tuple(SPLITS))
    parser.add_argument("--imgsz", type=int)
    args = parser.parse_args()
    if args.mode:
        if not args.model or not args.split or not args.imgsz:
            parser.error("--mode requires --model, --split, and --imgsz")
        if args.mode == "validation":
            run_validation_worker(args.model, args.split, args.imgsz)
        else:
            run_operational_worker(args.model, args.split, args.imgsz)
        return 0
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        print("CUDA is required for this controlled evaluation.", file=sys.stderr)
        return 2
    payloads = []
    for split in SPLITS:
        for imgsz in IMAGE_SIZES:
            for model_label in MODELS:
                print(
                    f"Running {model_label} on {split} at {imgsz}",
                    flush=True,
                )
                payloads.append(ensure_run(model_label, split, imgsz))
    rows = [flatten(payload) for payload in payloads]
    rows.sort(key=lambda row: (list(SPLITS).index(row["split"]), row["imgsz"], row["model"]))
    fields = list(rows[0].keys())
    write_csv(OUTPUT_DIR / "results.csv", rows, fields)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps({"rows": rows, "runs": payloads}, indent=2),
        encoding="utf-8",
    )
    write_report(rows, OUTPUT_DIR)
    print(json.dumps(rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
