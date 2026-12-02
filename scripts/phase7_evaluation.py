"""Phase 7 detector evaluation and test-set error analysis for SiteSentinel AI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_YAML = PROJECT_ROOT / "datasets" / "ppe" / "data.yaml"
BEST = PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe" / "weights" / "best.pt"
OUT = PROJECT_ROOT / "outputs" / "phase7_evaluation"
DETECTOR_OUT = OUT / "detector"
ERROR_OUT = OUT / "error_analysis"
NAMES = {0: "helmet", 1: "head", 2: "vest"}
NAME_TO_ID = {value: key for key, value in NAMES.items()}
COLORS = {0: (220, 40, 40), 1: (240, 160, 20), 2: (30, 120, 220)}
CLASS_IDS = [0, 1, 2]
IOU_MATCH = 0.5
IOU_GOOD = 0.7
DUPLICATE_IOU = 0.5
OVERLAP_IOU = 0.3
SMALL_AREA = 32 * 32
MEDIUM_AREA = 96 * 96


def log(message: str) -> None:
    print(f"[phase7] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def gpu_query() -> dict:
    fields = [
        "name",
        "driver_version",
        "memory.total",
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
            [
                "nvidia-smi",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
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
    return {
        "created_utc": now_utc(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu": gpu_query(),
    }


def load_yaml(path: Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_split_root(data: dict) -> Path:
    root = Path(data["path"])
    if not root.is_absolute():
        root = (DATA_YAML.parent / root).resolve()
    return root


def load_test_items(data: dict) -> list[dict]:
    root = resolve_split_root(data)
    images_dir = root / data["test"]
    labels_dir = images_dir.parent / "labels"
    items: list[dict] = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = labels_dir / f"{image_path.stem}.txt"
        gt = read_yolo_labels(label_path, width, height)
        counts = Counter(int(box["cls"]) for box in gt)
        items.append(
            {
                "name": image_path.stem,
                "image": image_path,
                "label": label_path,
                "width": int(width),
                "height": int(height),
                "gt": gt,
                "counts": counts,
            }
        )
    return items


def read_yolo_labels(path: Path, width: int, height: int) -> list[dict]:
    boxes: list[dict] = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        if cls not in NAMES:
            continue
        x1 = (xc - bw / 2.0) * width
        y1 = (yc - bh / 2.0) * height
        x2 = (xc + bw / 2.0) * width
        y2 = (yc + bh / 2.0) * height
        boxes.append(
            {
                "cls": cls,
                "xyxy": [x1, y1, x2, y2],
                "area": max(0.0, x2 - x1) * max(0.0, y2 - y1),
            }
        )
    return boxes


def parse_prediction_file(path: Path, width: int, height: int) -> list[dict]:
    predictions: list[dict] = []
    if not path.is_file():
        return predictions
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, bw, bh, conf = map(float, parts[1:6])
        except ValueError:
            continue
        if cls not in NAMES:
            continue
        x1 = (xc - bw / 2.0) * width
        y1 = (yc - bh / 2.0) * height
        x2 = (xc + bw / 2.0) * width
        y2 = (yc + bh / 2.0) * height
        predictions.append(
            {
                "cls": cls,
                "conf": conf,
                "xyxy": [
                    max(0.0, min(float(width), x1)),
                    max(0.0, min(float(height), y1)),
                    max(0.0, min(float(width), x2)),
                    max(0.0, min(float(height), y2)),
                ],
            }
        )
    return predictions


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    intersection = iw * ih
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def area_bucket(area: float) -> str:
    if area < SMALL_AREA:
        return "small"
    if area < MEDIUM_AREA:
        return "medium"
    return "large"


def annotate_gt_context(gt: list[dict]) -> None:
    for index, box in enumerate(gt):
        max_iou = 0.0
        for other_index, other in enumerate(gt):
            if index == other_index:
                continue
            max_iou = max(max_iou, box_iou(box["xyxy"], other["xyxy"]))
        box["max_gt_iou"] = max_iou
        box["overlapped"] = max_iou >= OVERLAP_IOU
        box["crowded"] = len(gt) >= 10
        box["area_bucket"] = area_bucket(box["area"])


def match_image(gt: list[dict], predictions: list[dict]) -> tuple[list[dict], list[dict]]:
    gt_boxes = [dict(box, matched=False, match_pred_index=None, match_iou=0.0) for box in gt]
    preds = [dict(box, status=None, match_gt_index=None, match_iou=0.0, duplicate=False) for box in predictions]
    preds.sort(key=lambda item: (-item["conf"], item["xyxy"][0], item["xyxy"][1]))

    for pred_index, pred in enumerate(preds):
        for earlier in preds[:pred_index]:
            if earlier["cls"] == pred["cls"] and box_iou(pred["xyxy"], earlier["xyxy"]) >= DUPLICATE_IOU:
                pred["duplicate"] = True
                break

        best_same_index = None
        best_same_iou = 0.0
        for gt_index, gt_box in enumerate(gt_boxes):
            if gt_box["matched"]:
                continue
            value = box_iou(pred["xyxy"], gt_box["xyxy"])
            if gt_box["cls"] == pred["cls"] and value > best_same_iou:
                best_same_iou = value
                best_same_index = gt_index
        if best_same_index is not None and best_same_iou >= IOU_MATCH:
            gt_boxes[best_same_index]["matched"] = True
            gt_boxes[best_same_index]["match_pred_index"] = pred_index
            gt_boxes[best_same_index]["match_iou"] = best_same_iou
            pred["status"] = "tp"
            pred["match_gt_index"] = best_same_index
            pred["match_iou"] = best_same_iou
            continue

        best_other_index = None
        best_other_iou = 0.0
        for gt_index, gt_box in enumerate(gt_boxes):
            if gt_box["matched"]:
                continue
            value = box_iou(pred["xyxy"], gt_box["xyxy"])
            if value > best_other_iou:
                best_other_iou = value
                best_other_index = gt_index
        if best_other_index is not None and best_other_iou >= IOU_MATCH:
            gt_boxes[best_other_index]["matched"] = True
            gt_boxes[best_other_index]["match_pred_index"] = pred_index
            gt_boxes[best_other_index]["match_iou"] = best_other_iou
            pred["status"] = "misclassified"
            pred["match_gt_index"] = best_other_index
            pred["match_iou"] = best_other_iou
            continue

        pred["status"] = "fp"

    for pred in preds:
        pred["duplicate"] = bool(pred["duplicate"] and pred["status"] == "fp")

    return gt_boxes, preds


def confusion_matrix(gt_boxes: list[dict], preds: list[dict]) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=np.int64)
    for gt_box in gt_boxes:
        if gt_box["matched"]:
            pred = preds[gt_box["match_pred_index"]]
            matrix[gt_box["cls"], pred["cls"]] += 1
        else:
            matrix[gt_box["cls"], 3] += 1
    for pred in preds:
        if pred["status"] == "fp":
            matrix[3, pred["cls"]] += 1
    return matrix


def oper_metrics(matrix: np.ndarray) -> dict:
    payload = {}
    for cls in CLASS_IDS:
        tp = int(matrix[cls, cls])
        gt_count = int(matrix[cls, :].sum())
        pred_count = int(matrix[:, cls].sum())
        missed = int(matrix[cls, 3])
        misclassified_out = int(gt_count - tp - missed)
        misclassified_in = int(pred_count - tp - int(matrix[3, cls]))
        fn_total = int(gt_count - tp)
        fp_total = int(pred_count - tp)
        precision = tp / pred_count if pred_count else 0.0
        recall = tp / gt_count if gt_count else 0.0
        recall_unmatched = tp / (tp + missed) if tp + missed else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        payload[NAMES[cls]] = {
            "gt": gt_count,
            "predictions": pred_count,
            "tp": tp,
            "fp": fp_total,
            "fn": fn_total,
            "missed": missed,
            "gt_misclassified_out": misclassified_out,
            "pred_misclassified_in": misclassified_in,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "recall_unmatched_only": round(recall_unmatched, 6),
            "f1": round(f1, 6),
        }

    tp = sum(int(matrix[cls, cls]) for cls in CLASS_IDS)
    gt_total = int(matrix[:3, :].sum())
    pred_total = int(matrix[:, :3].sum())
    missed_total = int(matrix[:3, 3].sum())
    misclassified_total = int(gt_total - tp - missed_total)
    fp_total = int(pred_total - tp)
    precision = tp / pred_total if pred_total else 0.0
    recall = tp / gt_total if gt_total else 0.0
    recall_unmatched = tp / (tp + missed_total) if tp + missed_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    payload["overall"] = {
        "gt": gt_total,
        "predictions": pred_total,
        "tp": tp,
        "fp": fp_total,
        "fn": int(gt_total - tp),
        "missed": missed_total,
        "misclassified": misclassified_total,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "recall_unmatched_only": round(recall_unmatched, 6),
        "f1": round(f1, 6),
    }
    return payload


def matrix_to_rows(matrix: np.ndarray) -> list[dict]:
    labels = [NAMES[cls] for cls in CLASS_IDS] + ["background"]
    rows = []
    for row_index, row_label in enumerate(labels):
        row = {"true": row_label}
        for column_index, column_label in enumerate(labels):
            row[column_label] = int(matrix[row_index, column_index])
        rows.append(row)
    return rows


def plot_matrix(matrix: np.ndarray, path: Path, normalize: bool) -> None:
    labels = [NAMES[cls] for cls in CLASS_IDS] + ["background"]
    values = matrix.astype(np.float64)
    if normalize:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=160)
    image = ax.imshow(values, cmap="Blues", vmin=0.0, vmax=1.0 if normalize else None)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test confusion matrix (confidence >= 0.25, IoU 0.5)")
    threshold = values.max() * 0.55 if values.size else 0.0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            text = f"{values[row, column]:.2f}" if normalize else f"{int(values[row, column])}"
            ax.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color="white" if values[row, column] > threshold else "black",
                fontsize=9,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def extract_class_metrics(result) -> list[dict]:
    rows = []
    box = result.box
    names = {int(key): str(value) for key, value in result.names.items()}
    ap_index = list(getattr(box, "ap_class_index", []))
    for row_index, class_id in enumerate(ap_index):
        rows.append(
            {
                "class_id": int(class_id),
                "class": names.get(int(class_id), str(class_id)),
                "precision_ultralytics": round(float(box.p[row_index]), 6),
                "recall_ultralytics": round(float(box.r[row_index]), 6),
                "mAP50": round(float(box.ap50[row_index]), 6),
                "mAP50_95": round(float(box.ap[row_index]), 6),
            }
        )
    return rows


def run_validation(
    label: str,
    conf: float,
    save_txt: bool,
    project_name: str,
) -> tuple[object, dict]:
    log(f"Running {label} test validation (conf={conf}, save_txt={save_txt})")
    started = now_utc()
    model = YOLO(str(BEST))
    result = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        conf=conf,
        iou=0.7,
        plots=True,
        save_txt=save_txt,
        save_conf=save_txt,
        save_json=False,
        project=str(DETECTOR_OUT / project_name),
        name="test",
        exist_ok=True,
        verbose=False,
        workers=4,
    )
    payload = {
        "label": label,
        "conf": conf,
        "started_utc": started,
        "finished_utc": now_utc(),
        "save_dir": str(result.save_dir),
        "speed_ms_per_image": {key: round(float(value), 6) for key, value in result.speed.items()},
        "results_dict": {key: float(value) for key, value in result.results_dict.items()},
        "nt_per_class": [int(value) for value in np.asarray(result.nt_per_class).tolist()],
        "names": {int(key): str(value) for key, value in result.names.items()},
    }
    return result, payload


def build_error_rows(
    items: list[dict],
    prediction_dir: Path,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict, dict]:
    gt_rows: list[dict] = []
    pred_rows: list[dict] = []
    error_rows: list[dict] = []
    image_rows: list[dict] = []
    image_errors: dict[str, list[dict]] = defaultdict(list)
    totals = Counter()
    area_totals: dict[tuple[str, str], Counter] = defaultdict(Counter)
    overlap_totals: dict[tuple[str, bool], Counter] = defaultdict(Counter)
    crowd_totals: dict[tuple[str, bool], Counter] = defaultdict(Counter)
    matrix_total = np.zeros((4, 4), dtype=np.int64)

    for item_index, item in enumerate(items):
        if item_index % 250 == 0:
            log(f"Error analysis: {item_index}/{len(items)}")
        gt = [dict(box) for box in item["gt"]]
        annotate_gt_context(gt)
        predictions = parse_prediction_file(prediction_dir / f"{item['name']}.txt", item["width"], item["height"])
        gt_boxes, preds = match_image(gt, predictions)
        matrix = confusion_matrix(gt_boxes, preds)
        matrix_total += matrix
        crowded = len(gt_boxes) >= 10

        image_counter = Counter()
        for gt_index, gt_box in enumerate(gt_boxes):
            cls_name = NAMES[gt_box["cls"]]
            bucket = gt_box["area_bucket"]
            if gt_box["matched"]:
                pred = preds[gt_box["match_pred_index"]]
                status = "tp" if pred["cls"] == gt_box["cls"] else "misclassified"
                pred_cls = NAMES[pred["cls"]]
                iou_value = gt_box["match_iou"]
            else:
                status = "missed"
                pred_cls = ""
                iou_value = 0.0
            area_totals[(cls_name, bucket)]["gt"] += 1
            area_totals[(cls_name, bucket)][status] += 1
            overlap_totals[(cls_name, bool(gt_box["overlapped"]))]["gt"] += 1
            overlap_totals[(cls_name, bool(gt_box["overlapped"]))][status] += 1
            crowd_totals[(cls_name, bool(crowded))]["gt"] += 1
            crowd_totals[(cls_name, bool(crowded))][status] += 1
            if status != "tp":
                totals[status] += 1
                image_counter[status] += 1
                error = {
                    "image": item["name"],
                    "error_type": "missed_detection" if status == "missed" else "misclassified_detection",
                    "gt_index": gt_index,
                    "gt_class": cls_name,
                    "pred_class": pred_cls,
                    "confidence": round(float(pred["conf"]), 6) if status == "misclassified" else "",
                    "iou": round(float(iou_value), 6) if status == "misclassified" else "",
                    "gt_area": round(float(gt_box["area"]), 2),
                    "area_bucket": bucket,
                    "gt_max_iou": round(float(gt_box["max_gt_iou"]), 6),
                    "overlapped": bool(gt_box["overlapped"]),
                    "crowded_image": bool(crowded),
                    "image_gt_total": len(gt_boxes),
                    "image_pred_total": len(preds),
                }
                error_rows.append(error)
                image_errors[item["name"]].append(error)
            gt_rows.append(
                {
                    "image": item["name"],
                    "gt_index": gt_index,
                    "class": cls_name,
                    "x1": round(float(gt_box["xyxy"][0]), 2),
                    "y1": round(float(gt_box["xyxy"][1]), 2),
                    "x2": round(float(gt_box["xyxy"][2]), 2),
                    "y2": round(float(gt_box["xyxy"][3]), 2),
                    "area": round(float(gt_box["area"]), 2),
                    "area_bucket": bucket,
                    "max_gt_iou": round(float(gt_box["max_gt_iou"]), 6),
                    "overlapped": bool(gt_box["overlapped"]),
                    "crowded_image": bool(crowded),
                    "status": status,
                    "pred_class": pred_cls,
                    "match_iou": round(float(iou_value), 6) if status != "missed" else "",
                }
            )

        for pred_index, pred in enumerate(preds):
            cls_name = NAMES[pred["cls"]]
            status = pred["status"]
            if pred["duplicate"]:
                totals["duplicate"] += 1
                image_counter["duplicate"] += 1
            if status == "fp":
                totals["fp"] += 1
                image_counter["fp"] += 1
                error = {
                    "image": item["name"],
                    "error_type": "duplicate_detection" if pred["duplicate"] else "false_positive",
                    "gt_index": "",
                    "gt_class": "",
                    "pred_class": cls_name,
                    "confidence": round(float(pred["conf"]), 6),
                    "iou": round(float(pred["match_iou"]), 6),
                    "gt_area": "",
                    "area_bucket": area_bucket(
                        max(0.0, pred["xyxy"][2] - pred["xyxy"][0])
                        * max(0.0, pred["xyxy"][3] - pred["xyxy"][1])
                    ),
                    "gt_max_iou": "",
                    "overlapped": "",
                    "crowded_image": bool(crowded),
                    "image_gt_total": len(gt_boxes),
                    "image_pred_total": len(preds),
                    "duplicate": bool(pred["duplicate"]),
                }
                error_rows.append(error)
                image_errors[item["name"]].append(error)
            pred_rows.append(
                {
                    "image": item["name"],
                    "pred_index": pred_index,
                    "class": cls_name,
                    "confidence": round(float(pred["conf"]), 6),
                    "x1": round(float(pred["xyxy"][0]), 2),
                    "y1": round(float(pred["xyxy"][1]), 2),
                    "x2": round(float(pred["xyxy"][2]), 2),
                    "y2": round(float(pred["xyxy"][3]), 2),
                    "status": status,
                    "matched_gt_class": NAMES[gt_boxes[pred["match_gt_index"]]["cls"]]
                    if pred["match_gt_index"] is not None
                    else "",
                    "match_iou": round(float(pred["match_iou"]), 6),
                    "duplicate": bool(pred["duplicate"]),
                }
            )

        gt_by_class = Counter(NAMES[box["cls"]] for box in gt_boxes)
        pred_by_class = Counter(NAMES[box["cls"]] for box in preds)
        image_rows.append(
            {
                "image": item["name"],
                "width": item["width"],
                "height": item["height"],
                "gt_total": len(gt_boxes),
                "pred_total": len(preds),
                "tp": sum(1 for box in gt_boxes if box["matched"] and NAMES[box["cls"]] == NAMES[preds[box["match_pred_index"]]["cls"]]),
                "missed": sum(1 for box in gt_boxes if not box["matched"]),
                "misclassified": sum(1 for box in gt_boxes if box["matched"] and NAMES[box["cls"]] != NAMES[preds[box["match_pred_index"]]["cls"]]),
                "fp": sum(1 for pred in preds if pred["status"] == "fp"),
                "duplicates": sum(1 for pred in preds if pred["duplicate"]),
                "gt_helmet": gt_by_class["helmet"],
                "gt_head": gt_by_class["head"],
                "gt_vest": gt_by_class["vest"],
                "pred_helmet": pred_by_class["helmet"],
                "pred_head": pred_by_class["head"],
                "pred_vest": pred_by_class["vest"],
                "error_total": len(image_errors[item["name"]]),
            }
        )

    def ratio(counter: Counter, key: str) -> float:
        value = counter.get(key, 0)
        total = counter.get("gt", 0)
        return round(value / total, 6) if total else 0.0

    summary = {
        "totals": dict(totals),
        "class_operating_point": {
            class_name: oper_metrics(matrix_total)[class_name]
            for class_name in NAMES.values()
        },
        "area_buckets": {
            f"{class_name}:{bucket}": {
                "gt": int(counter["gt"]),
                "tp": int(counter["tp"]),
                "missed": int(counter["missed"]),
                "misclassified": int(counter["misclassified"]),
                "recall": ratio(counter, "tp"),
            }
            for (class_name, bucket), counter in sorted(area_totals.items())
        },
        "overlap": {
            f"{class_name}:{'overlapped' if overlapped else 'isolated'}": {
                "gt": int(counter["gt"]),
                "tp": int(counter["tp"]),
                "missed": int(counter["missed"]),
                "misclassified": int(counter["misclassified"]),
                "recall": ratio(counter, "tp"),
            }
            for (class_name, overlapped), counter in sorted(overlap_totals.items())
        },
        "crowded": {
            f"{class_name}:{'crowded' if crowded else 'sparse'}": {
                "gt": int(counter["gt"]),
                "tp": int(counter["tp"]),
                "missed": int(counter["missed"]),
                "misclassified": int(counter["misclassified"]),
                "recall": ratio(counter, "tp"),
            }
            for (class_name, crowded), counter in sorted(crowd_totals.items())
        },
        "confusion_matrix": matrix_total.tolist(),
        "operating_point_metrics": oper_metrics(matrix_total),
        "images_with_errors": sum(1 for row in image_rows if row["error_total"] > 0),
        "images": len(image_rows),
    }
    return gt_rows, pred_rows, error_rows, image_rows, summary, image_errors


def draw_dashed_rectangle(draw, xy, outline, width=2, dash=8, gap=5):
    x1, y1, x2, y2 = xy
    for x in range(int(x1), int(x2), dash + gap):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=outline, width=width)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=outline, width=width)
    for y in range(int(y1), int(y2), dash + gap):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=outline, width=width)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=outline, width=width)


def draw_error_overlay(
    item: dict,
    gt_boxes: list[dict],
    preds: list[dict],
    output_path: Path,
    category: str,
    title: str,
) -> None:
    with Image.open(item["image"]) as image:
        canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    line_w = max(2, int(round(min(canvas.width, canvas.height) / 260)))
    label_font = font(max(11, int(round(min(canvas.width, canvas.height) / 48))))

    def label(x: int, y: int, text: str, color: tuple[int, int, int]) -> None:
        text_width = draw.textlength(text, font=label_font)
        box_top = max(0, y - 16)
        draw.rectangle([x, box_top, x + text_width + 4, box_top + 15], fill=color)
        draw.text((x + 2, box_top + 1), text, fill=(255, 255, 255), font=label_font)

    for gt_box in gt_boxes:
        x1, y1, x2, y2 = [int(round(value)) for value in gt_box["xyxy"]]
        if not gt_box["matched"]:
            color = (220, 38, 38)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w + 1)
            label(x1, y1, f"MISSED {NAMES[gt_box['cls']]}", color)
        elif preds[gt_box["match_pred_index"]]["cls"] != gt_box["cls"]:
            pred_cls = preds[gt_box["match_pred_index"]]["cls"]
            color = (147, 51, 234)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w + 1)
            label(x1, y1, f"{NAMES[gt_box['cls']]}->{NAMES[pred_cls]}", color)
        else:
            color = (22, 163, 74)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

    for pred in preds:
        if pred["status"] != "fp":
            continue
        x1, y1, x2, y2 = [int(round(value)) for value in pred["xyxy"]]
        if pred["duplicate"]:
            draw_dashed_rectangle(draw, (x1, y1, x2, y2), (202, 138, 4), width=line_w, dash=10, gap=5)
            label(x1, y1, f"DUP {NAMES[pred['cls']]} {pred['conf']:.2f}", (202, 138, 4))
        else:
            color = (234, 88, 12)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
            label(x1, y1, f"FP {NAMES[pred['cls']]} {pred['conf']:.2f}", color)

    tp = sum(1 for gt_box in gt_boxes if gt_box["matched"] and preds[gt_box["match_pred_index"]]["cls"] == gt_box["cls"])
    missed = sum(1 for gt_box in gt_boxes if not gt_box["matched"])
    misclassified = sum(
        1
        for gt_box in gt_boxes
        if gt_box["matched"] and preds[gt_box["match_pred_index"]]["cls"] != gt_box["cls"]
    )
    fp = sum(1 for pred in preds if pred["status"] == "fp")
    duplicates = sum(1 for pred in preds if pred["duplicate"])
    header_h = 84
    out = Image.new("RGB", (canvas.width, canvas.height + header_h), (248, 248, 248))
    out.paste(canvas, (0, header_h))
    hdraw = ImageDraw.Draw(out)
    title_font = font(max(13, int(round(min(canvas.width, canvas.height) / 34))))
    hdraw.text((7, 5), f"{category}: {title}", fill=(20, 20, 20), font=title_font)
    detail = f"TP {tp} | MISSED {missed} | MISCLASS {misclassified} | FP {fp} | DUP {duplicates} | GT {len(gt_boxes)} | PRED {len(preds)}"
    hdraw.text((7, 26), detail, fill=(55, 55, 55), font=font(max(11, int(round(min(canvas.width, canvas.height) / 48)))))
    legend_rows = [
        [("matched GT", (22, 163, 74)), ("missed GT", (220, 38, 38)), ("misclass GT", (147, 51, 234))],
        [("false positive", (234, 88, 12)), ("duplicate FP", (202, 138, 4))],
    ]
    legend_font = font(11)
    for row_index, legend in enumerate(legend_rows):
        x = 7
        y = 44 + row_index * 17
        for text, color in legend:
            hdraw.rectangle([x, y + 2, x + 10, y + 12], fill=color)
            hdraw.text((x + 14, y), text, fill=(45, 45, 45), font=legend_font)
            x += 14 + int(hdraw.textlength(text, font=legend_font)) + 14
    out.save(output_path, quality=93)


def select_representatives(
    items_by_name: dict[str, dict],
    image_errors: dict[str, list[dict]],
    limit_per_category: int = 2,
) -> list[dict]:
    categories = [
        ("missed_helmet", lambda error: error["error_type"] == "missed_detection" and error["gt_class"] == "helmet"),
        ("missed_head", lambda error: error["error_type"] == "missed_detection" and error["gt_class"] == "head"),
        ("missed_vest", lambda error: error["error_type"] == "missed_detection" and error["gt_class"] == "vest"),
        ("false_helmet", lambda error: error["error_type"] == "false_positive" and error["pred_class"] == "helmet"),
        ("false_head", lambda error: error["error_type"] == "false_positive" and error["pred_class"] == "head"),
        ("false_vest", lambda error: error["error_type"] == "false_positive" and error["pred_class"] == "vest"),
        ("duplicate", lambda error: error["error_type"] == "duplicate_detection"),
        ("small_distant", lambda error: error["error_type"] == "missed_detection" and error["area_bucket"] == "small"),
        ("occlusion_overlap", lambda error: error["error_type"] == "missed_detection" and (error["overlapped"] or error["crowded_image"])),
        ("class_confusion", lambda error: error["error_type"] == "misclassified_detection"),
    ]
    used: set[str] = set()
    selected: list[dict] = []
    for category, predicate in categories:
        ranked = []
        for name, errors in image_errors.items():
            matches = [error for error in errors if predicate(error)]
            if matches:
                ranked.append((len(matches), name))
        ranked.sort(key=lambda value: (-value[0], value[1]))
        preferred = [value for value in ranked if 2 <= value[0] <= 15]
        pool = preferred + [value for value in ranked if value not in preferred]
        added = 0
        for count, name in pool:
            if name in used:
                continue
            used.add(name)
            selected.append(
                {
                    "category": category,
                    "image": name,
                    "matching_errors": count,
                    "image_path": str(items_by_name[name]["image"]),
                }
            )
            added += 1
            if added >= limit_per_category:
                break
    return selected


def generate_examples(
    items: list[dict],
    prediction_dir: Path,
    image_errors: dict[str, list[dict]],
    selected: list[dict],
) -> list[dict]:
    items_by_name = {item["name"]: item for item in items}
    examples_dir = ERROR_OUT / "examples"
    if examples_dir.exists():
        shutil.rmtree(examples_dir)
    examples_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for entry in selected:
        item = items_by_name[entry["image"]]
        gt = [dict(box) for box in item["gt"]]
        annotate_gt_context(gt)
        predictions = parse_prediction_file(prediction_dir / f"{item['name']}.txt", item["width"], item["height"])
        gt_boxes, preds = match_image(gt, predictions)
        output_path = examples_dir / f"{item['name']}_{entry['category']}.jpg"
        draw_error_overlay(
            item,
            gt_boxes,
            preds,
            output_path,
            entry["category"],
            item["name"],
        )
        entry = dict(entry)
        entry["output"] = str(output_path.relative_to(OUT))
        generated.append(entry)

        if entry["category"] == "small_distant":
            missed_small = [
                box for box in gt_boxes if not box["matched"] and box["area_bucket"] == "small"
            ]
            if missed_small:
                x1 = max(0, int(min(box["xyxy"][0] for box in missed_small)) - 40)
                y1 = max(0, int(min(box["xyxy"][1] for box in missed_small)) - 40)
                x2 = min(item["width"], int(max(box["xyxy"][2] for box in missed_small)) + 40)
                y2 = min(item["height"], int(max(box["xyxy"][3] for box in missed_small)) + 40)
                with Image.open(item["image"]) as image:
                    crop = image.convert("RGB").crop((x1, y1, x2, y2))
                scale = max(1.0, min(4.0, 420.0 / max(1, crop.width)))
                crop = crop.resize(
                    (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                    Image.Resampling.LANCZOS,
                )
                crop_path = examples_dir / f"{item['name']}_{entry['category']}_crop.jpg"
                crop.save(crop_path, quality=94)
                entry["crop_output"] = str(crop_path.relative_to(OUT))
        generated[-1] = entry
    return generated


def main(argv: list[str] | None = None) -> int:
    global BEST, DATA_YAML, OUT, DETECTOR_OUT, ERROR_OUT

    parser = argparse.ArgumentParser(description="Phase 7 detector test evaluation and error analysis")
    parser.add_argument("--skip-val", action="store_true", help="Reuse the completed Ultralytics test validation outputs.")
    parser.add_argument("--standard-conf", type=float, default=0.001)
    parser.add_argument("--operational-conf", type=float, default=0.25)
    parser.add_argument("--model", type=Path, default=BEST)
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args(argv)

    BEST = args.model.resolve()
    DATA_YAML = args.data.resolve()
    OUT = args.output.resolve()
    DETECTOR_OUT = OUT / "detector"
    ERROR_OUT = OUT / "error_analysis"

    if BEST.is_file() is False:
        raise FileNotFoundError(BEST)
    DETECTOR_OUT.mkdir(parents=True, exist_ok=True)
    ERROR_OUT.mkdir(parents=True, exist_ok=True)

    data = load_yaml(DATA_YAML)
    names = data["names"]
    if isinstance(names, dict):
        names_list = [str(names[index]).lower() for index in range(int(data["nc"]))]
    else:
        names_list = [str(value).lower() for value in names]
    if int(data["nc"]) != 3 or names_list != ["helmet", "head", "vest"]:
        raise ValueError(f"Unexpected data.yaml names: {data.get('names')}")
    log(f"Dataset root: {resolve_split_root(data)}")
    items = load_test_items(data)
    gt_counts = Counter()
    for item in items:
        gt_counts.update(item["counts"])
    log(f"Test images: {len(items)} | GT objects: {sum(gt_counts.values())} | classes: {dict(gt_counts)}")
    write_csv(
        DETECTOR_OUT / "test_images.csv",
        [
            {
                "image": item["name"],
                "path": str(item["image"]),
                "width": item["width"],
                "height": item["height"],
                "gt_helmet": item["counts"].get(0, 0),
                "gt_head": item["counts"].get(1, 0),
                "gt_vest": item["counts"].get(2, 0),
                "gt_total": sum(item["counts"].values()),
            }
            for item in items
        ],
        ["image", "path", "width", "height", "gt_helmet", "gt_head", "gt_vest", "gt_total"],
    )
    write_json(
        DETECTOR_OUT / "dataset_summary.json",
        {
            "data_yaml": str(DATA_YAML),
            "split": "test",
            "images": len(items),
            "gt_total": int(sum(gt_counts.values())),
            "gt_by_class": {NAMES[cls]: int(gt_counts.get(cls, 0)) for cls in CLASS_IDS},
            "image_dimensions": dict(Counter(f"{item['width']}x{item['height']}" for item in items)),
            "note": "The test split is used for final evaluation only and never for model or threshold selection.",
        },
    )

    model = YOLO(str(BEST))
    checkpoint_info = {
        "best": {
            "path": str(BEST),
            "size_bytes": BEST.stat().st_size,
            "sha256": sha256(BEST),
            "task": model.task,
            "names": {int(key): str(value) for key, value in model.names.items()},
            "parameters": int(sum(parameter.numel() for parameter in model.model.parameters())),
        }
    }
    write_json(DETECTOR_OUT / "checkpoint.json", checkpoint_info)

    environment_start = environment()
    if args.skip_val:
        standard_payload = json.loads((DETECTOR_OUT / "test_val_metrics.json").read_text(encoding="utf-8"))
        operational_payload = json.loads((DETECTOR_OUT / "test_operational_metrics.json").read_text(encoding="utf-8"))
        standard_meta = standard_payload["run"]
        operational_meta = operational_payload["run"]
        operational_result = None
    else:
        standard_result, standard_meta = run_validation(
            "standard",
            args.standard_conf,
            save_txt=False,
            project_name="ultralytics_standard",
        )
        standard_payload = {
            "overall": {
                "precision": round(float(standard_result.box.mp), 6),
                "recall": round(float(standard_result.box.mr), 6),
                "mAP50": round(float(standard_result.box.map50), 6),
                "mAP50_95": round(float(standard_result.box.map), 6),
            },
            "per_class": extract_class_metrics(standard_result),
            "run": standard_meta,
        }
        write_json(DETECTOR_OUT / "test_val_metrics.json", standard_payload)

        operational_result, operational_meta = run_validation(
            "operational",
            args.operational_conf,
            save_txt=True,
            project_name="ultralytics_conf025",
        )
        operational_payload = {
            "overall_ultralytics": {
                "precision": round(float(operational_result.box.mp), 6),
                "recall": round(float(operational_result.box.mr), 6),
                "mAP50": round(float(operational_result.box.map50), 6),
                "mAP50_95": round(float(operational_result.box.map), 6),
            },
            "per_class_ultralytics": extract_class_metrics(operational_result),
            "run": operational_meta,
            "note": "Ultralytics per-class P/R are reported at the best-F1 operating point; the confusion matrix and error tables below use the fixed 0.25 deployment threshold.",
        }
        write_json(DETECTOR_OUT / "test_operational_metrics.json", operational_payload)

    prediction_dir = Path(operational_meta["save_dir"]) / "labels"
    label_count = len(list(prediction_dir.glob("*.txt"))) if prediction_dir.is_dir() else 0
    log(f"Saved prediction files: {label_count} in {prediction_dir}")

    gt_rows, pred_rows, error_rows, image_rows, summary, image_errors = build_error_rows(items, prediction_dir)
    write_csv(
        ERROR_OUT / "ground_truth.csv",
        gt_rows,
        ["image", "gt_index", "class", "x1", "y1", "x2", "y2", "area", "area_bucket", "max_gt_iou", "overlapped", "crowded_image", "status", "pred_class", "match_iou"],
    )
    write_csv(
        ERROR_OUT / "predictions.csv",
        pred_rows,
        ["image", "pred_index", "class", "confidence", "x1", "y1", "x2", "y2", "status", "matched_gt_class", "match_iou", "duplicate"],
    )
    write_csv(
        ERROR_OUT / "errors.csv",
        error_rows,
        ["image", "error_type", "gt_index", "gt_class", "pred_class", "confidence", "iou", "gt_area", "area_bucket", "gt_max_iou", "overlapped", "crowded_image", "image_gt_total", "image_pred_total", "duplicate"],
    )
    write_csv(
        ERROR_OUT / "per_image.csv",
        image_rows,
        ["image", "width", "height", "gt_total", "pred_total", "tp", "missed", "misclassified", "fp", "duplicates", "gt_helmet", "gt_head", "gt_vest", "pred_helmet", "pred_head", "pred_vest", "error_total"],
    )

    class_rows = []
    for class_name, metrics in summary["operating_point_metrics"].items():
        if class_name == "overall":
            continue
        row = {"class": class_name}
        row.update(metrics)
        class_rows.append(row)
    write_csv(
        ERROR_OUT / "per_class_operating_point.csv",
        class_rows,
        ["class", "gt", "predictions", "tp", "fp", "fn", "missed", "gt_misclassified_out", "pred_misclassified_in", "precision", "recall", "recall_unmatched_only", "f1"],
    )
    write_csv(
        ERROR_OUT / "area_bucket_metrics.csv",
        [{"class_bucket": key, **value} for key, value in summary["area_buckets"].items()],
        ["class_bucket", "gt", "tp", "missed", "misclassified", "recall"],
    )

    error_by_class = defaultdict(Counter)
    for row in error_rows:
        class_name = row["gt_class"] if row["error_type"] in {"missed_detection", "misclassified_detection"} else row["pred_class"]
        error_by_class[class_name][row["error_type"]] += 1
    error_class_rows = []
    for class_name in NAMES.values():
        metrics = summary["operating_point_metrics"][class_name]
        errors = error_by_class[class_name]
        duplicate_fp = errors["duplicate_detection"]
        other_fp = errors["false_positive"]
        error_class_rows.append(
            {
                "class": class_name,
                "gt": metrics["gt"],
                "tp": metrics["tp"],
                "missed": errors["missed_detection"],
                "misclassified_out": errors["misclassified_detection"],
                "pred_misclassified_in": metrics["pred_misclassified_in"],
                "duplicate_fp": duplicate_fp,
                "other_fp": other_fp,
                "background_fp": duplicate_fp + other_fp,
                "total_fp": metrics["fp"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
            }
        )
    write_csv(
        ERROR_OUT / "error_counts_by_class.csv",
        error_class_rows,
        ["class", "gt", "tp", "missed", "misclassified_out", "pred_misclassified_in", "duplicate_fp", "other_fp", "background_fp", "total_fp", "precision", "recall"],
    )

    pair_counts = Counter(
        (row["gt_class"], row["pred_class"])
        for row in error_rows
        if row["error_type"] == "misclassified_detection"
    )
    write_csv(
        ERROR_OUT / "misclassification_pairs.csv",
        [{"true_class": true, "predicted_class": predicted, "count": count} for (true, predicted), count in pair_counts.most_common()],
        ["true_class", "predicted_class", "count"],
    )

    bins = [(0.25, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.01)]
    fp_rows = [row for row in error_rows if row["error_type"] in {"false_positive", "duplicate_detection"}]
    confidence_rows = []
    for class_name in NAMES.values():
        class_fp = [row for row in fp_rows if row["pred_class"] == class_name]
        for low, high in bins:
            selected = [row for row in class_fp if low <= float(row["confidence"]) < high]
            duplicate_fp = sum(1 for row in selected if row["error_type"] == "duplicate_detection")
            other_fp = len(selected) - duplicate_fp
            confidence_rows.append(
                {
                    "class": class_name,
                    "confidence_min": low,
                    "confidence_max": round(min(high, 1.0), 2),
                    "other_fp": other_fp,
                    "duplicate_fp": duplicate_fp,
                    "total_fp": len(selected),
                }
            )
    write_csv(
        ERROR_OUT / "false_positive_confidence.csv",
        confidence_rows,
        ["class", "confidence_min", "confidence_max", "other_fp", "duplicate_fp", "total_fp"],
    )

    top_images = sorted(image_rows, key=lambda row: (-int(row["error_total"]), row["image"]))[:20]
    write_csv(
        ERROR_OUT / "top_error_images.csv",
        top_images,
        ["image", "gt_total", "pred_total", "tp", "missed", "misclassified", "fp", "duplicates", "error_total"],
    )
    write_csv(
        ERROR_OUT / "overlap_metrics.csv",
        [{"class_overlap": key, **value} for key, value in summary["overlap"].items()],
        ["class_overlap", "gt", "tp", "missed", "misclassified", "recall"],
    )
    write_csv(
        ERROR_OUT / "crowded_metrics.csv",
        [{"class_crowded": key, **value} for key, value in summary["crowded"].items()],
        ["class_crowded", "gt", "tp", "missed", "misclassified", "recall"],
    )

    matrix = np.asarray(summary["confusion_matrix"], dtype=np.int64)
    write_csv(
        ERROR_OUT / "confusion_matrix_conf025.csv",
        matrix_to_rows(matrix),
        ["true", "helmet", "head", "vest", "background"],
    )
    plot_matrix(matrix, ERROR_OUT / "confusion_matrix_conf025.png", normalize=False)
    plot_matrix(matrix, ERROR_OUT / "confusion_matrix_conf025_normalized.png", normalize=True)

    selected = select_representatives({item["name"]: item for item in items}, image_errors)
    generated = generate_examples(items, prediction_dir, image_errors, selected)
    write_csv(
        ERROR_OUT / "representative_cases.csv",
        generated,
        ["category", "image", "matching_errors", "image_path", "output", "crop_output"],
    )

    background_fp = int(summary["totals"]["fp"])
    summary["totals"]["duplicate_share_of_fp"] = round(summary["totals"]["duplicate"] / background_fp, 6) if background_fp else 0.0
    summary["duplicate_definition"] = "A duplicate FP is an unmatched prediction with same-class IoU >= 0.5 to an earlier higher-confidence prediction; only FP predictions are counted."
    summary["representative_cases"] = generated
    summary["environment"] = environment_start
    summary["environment_end"] = environment()
    summary["operational_run"] = operational_meta
    summary["standard_run"] = standard_meta
    if operational_result is not None:
        summary["confusion_matrix_ultralytics_conf025"] = operational_result.confusion_matrix.matrix.tolist()
    write_json(ERROR_OUT / "error_summary.json", summary)
    write_json(
        DETECTOR_OUT / "run_metadata.json",
        {
            "created_utc": now_utc(),
            "data_yaml": str(DATA_YAML),
            "checkpoint": checkpoint_info,
            "standard": standard_payload,
            "operational": operational_payload,
            "environment": environment(),
            "notes": [
                "The test split was used only after the model and deployment thresholds had already been fixed.",
                "No checkpoint was trained, fine-tuned, or modified in Phase 7.",
                "Ultralytics per-class P/R use the best-F1 confidence unless explicitly stated otherwise.",
                "The fixed operational threshold is 0.25 and matching IoU is 0.5.",
            ],
        },
    )

    overall = summary["operating_point_metrics"]["overall"]
    log(
        "Test operating point: "
        f"precision={overall['precision']:.4f} recall={overall['recall']:.4f} "
        f"TP={overall['tp']} FP={overall['fp']} FN={overall['fn']} misclass={overall['misclassified']}"
    )
    for class_name in NAMES.values():
        metrics = summary["operating_point_metrics"][class_name]
        log(
            f"  {class_name}: gt={metrics['gt']} tp={metrics['tp']} fp={metrics['fp']} "
            f"missed={metrics['missed']} precision={metrics['precision']:.4f} recall={metrics['recall']:.4f}"
        )
    log(f"Representative examples: {len(generated)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
