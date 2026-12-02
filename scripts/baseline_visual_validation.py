"""Phase 2 baseline visual validation for SiteSentinel AI.

Loads the existing best.pt checkpoint, runs inference on a representative
selection of validation images, compares detections with the original YOLO
annotations, and writes annotated images / comparisons / error tables to
outputs/baseline_validation/.

This script does not train, fine-tune, or modify the checkpoint, and it never
reads the test split.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "datasets" / "ppe" / "data.yaml"
VAL_IMAGES = PROJECT_ROOT / "datasets" / "ppe" / "val" / "images"
VAL_LABELS = PROJECT_ROOT / "datasets" / "ppe" / "val" / "labels"
RUN_DIR = PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe"
BEST = RUN_DIR / "weights" / "best.pt"
LAST = RUN_DIR / "weights" / "last.pt"
OUT = PROJECT_ROOT / "outputs" / "baseline_validation"

NAMES = {0: "helmet", 1: "head", 2: "vest"}
COLORS = {0: (220, 40, 40), 1: (240, 160, 20), 2: (30, 120, 220)}
COLORS_BGR = {k: (v[2], v[1], v[0]) for k, v in COLORS.items()}
CONF = 0.25
IOU_NMS = 0.7
IOU_MATCH = 0.5
IOU_GOOD = 0.7
SEED = 42


def log(message: str) -> None:
    print(f"[baseline-validation] {message}", flush=True)


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def read_yolo_labels(path: Path, width: int, height: int) -> list[dict]:
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:5])
        boxes.append(
            {
                "cls": cls,
                "xyxy": [
                    (xc - w / 2) * width,
                    (yc - h / 2) * height,
                    (xc + w / 2) * width,
                    (yc + h / 2) * height,
                ],
            }
        )
    return boxes


def iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_split() -> list[dict]:
    items = []
    for img_path in sorted(VAL_IMAGES.glob("*")):
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            width, height = im.size
        label_path = VAL_LABELS / f"{img_path.stem}.txt"
        boxes = read_yolo_labels(label_path, width, height)
        counts = Counter(b["cls"] for b in boxes)
        items.append(
            {
                "name": img_path.stem,
                "image": img_path,
                "label": label_path,
                "width": width,
                "height": height,
                "gt": boxes,
                "counts": counts,
                "combo": tuple(sorted(counts)),
            }
        )
    return items


def source(name: str) -> str:
    return name.split("_", 1)[0]


def choose_representative(items: list[dict]) -> list[dict]:
    """Deterministic, category-balanced selection from the val split only."""
    by_name = {it["name"]: it for it in items}
    selected: list[tuple[str, str]] = []
    used: set[str] = set()

    def add(category: str, candidates: list[dict], limit: int) -> None:
        added = 0
        for item in candidates:
            if item["name"] in used:
                continue
            selected.append((category, item["name"]))
            used.add(item["name"])
            added += 1
            if added >= limit:
                break

    groups = defaultdict(list)
    for it in items:
        groups[it["combo"]].append(it)

    def sorted_by_total(pool, reverse=True):
        return sorted(pool, key=lambda x: (len(x["gt"]), x["name"]), reverse=reverse)

    head_only = sorted_by_total(groups.get((1,), []))
    add("head_only_crowded", head_only, 3)

    head_helmet = sorted(groups.get((0, 1), []), key=lambda x: (-x["counts"][1], -len(x["gt"]), x["name"]))
    add("helmet_and_uncovered_head", head_helmet, 2)

    helmet_vest = sorted_by_total(groups.get((0, 2), []))
    add("helmet_and_vest_crowded", helmet_vest, 2)
    add("helmet_and_vest_closeup", sorted(helmet_vest, key=lambda x: (len(x["gt"]), x["name"])), 2)

    vest_only = sorted_by_total(groups.get((2,), []))
    add("vest_only", vest_only, 2)

    helmet_only = sorted_by_total(groups.get((0,), []))
    for src in ("ds1", "ds2"):
        pool = [x for x in helmet_only if source(x["name"]) == src]
        if pool:
            add(f"helmet_only_closeup_{src}", sorted(pool, key=lambda x: (len(x["gt"]), x["name"])), 1)
            add(f"helmet_only_crowded_{src}", sorted(pool, key=lambda x: (-len(x["gt"]), x["name"])), 1)

    add("background_only", sorted(groups.get((), []), key=lambda x: x["name"]), 1)

    rng = random.Random(SEED)
    rng.shuffle(selected)
    picked = []
    for category, name in selected:
        item = dict(by_name[name])
        item["category"] = category
        picked.append(item)
    return picked


def draw_boxes(image: Image.Image, boxes: list[dict], title: str, show_conf: bool) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    scale = max(1.0, min(canvas.width, canvas.height) / 640.0)
    line_w = max(2, int(round(2 * scale)))
    fnt = font(max(14, int(round(16 * scale))))

    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        color = COLORS.get(box["cls"], (128, 128, 128))
        for offset in range(line_w):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
        label = NAMES.get(box["cls"], str(box["cls"]))
        if show_conf and "conf" in box:
            label += f" {box['conf']:.2f}"
        text_w = draw.textlength(label, font=fnt)
        tx, ty = x1, max(0, y1 - int(round(20 * scale)))
        draw.rectangle([tx, ty, tx + text_w + 6, ty + int(round(20 * scale))], fill=color)
        draw.text((tx + 3, ty), label, fill=(255, 255, 255), font=fnt)

    header_h = max(30, int(round(34 * scale)))
    out = Image.new("RGB", (canvas.width, canvas.height + header_h), (255, 255, 255))
    out.paste(canvas, (0, header_h))
    hdraw = ImageDraw.Draw(out)
    hdraw.text((6, max(2, header_h // 2 - 9)), title, fill=(20, 20, 20), font=font(max(14, int(round(18 * scale)))))
    return out


def side_by_side(left: Image.Image, right: Image.Image, path: Path) -> None:
    gap = 12
    h = max(left.height, right.height)
    out = Image.new("RGB", (left.width + right.width + gap, h), (245, 245, 245))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    out.save(path, quality=92)


def match_boxes(gt: list[dict], pred: list[dict]) -> dict:
    gt = [dict(b, matched=False) for b in gt]
    preds = sorted(pred, key=lambda b: b["conf"], reverse=True)
    tp = fp = misclass = 0
    matched_ious = []
    misclass_pairs = Counter()
    low_iou = []
    for pr in preds:
        best_same = None
        best_same_iou = 0.0
        for gi, g in enumerate(gt):
            if g["matched"]:
                continue
            val = iou(pr["xyxy"], g["xyxy"])
            if g["cls"] == pr["cls"] and val > best_same_iou:
                best_same_iou = val
                best_same = gi
        if best_same is not None and best_same_iou >= IOU_MATCH:
            gt[best_same]["matched"] = True
            tp += 1
            matched_ious.append(best_same_iou)
            if best_same_iou < IOU_GOOD:
                low_iou.append({"pred": pr, "gt": gt[best_same], "iou": best_same_iou})
            continue

        best_other = None
        best_other_iou = 0.0
        for gi, g in enumerate(gt):
            if g["matched"]:
                continue
            val = iou(pr["xyxy"], g["xyxy"])
            if val > best_other_iou:
                best_other_iou = val
                best_other = gi
        if best_other is not None and best_other_iou >= IOU_MATCH:
            gt[best_other]["matched"] = True
            misclass += 1
            misclass_pairs[(NAMES.get(gt[best_other]["cls"], "?"), NAMES.get(pr["cls"], "?"))] += 1
            continue
        fp += 1

    fn = sum(1 for g in gt if not g["matched"])
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "misclass": misclass,
        "matched_ious": matched_ious,
        "misclass_pairs": misclass_pairs,
        "low_iou": low_iou,
        "fn_boxes": [g for g in gt if not g["matched"]],
    }


def summarize(match: dict) -> dict:
    tp, fp, fn = match["tp"], match["fp"], match["fn"]
    precision = tp / (tp + fp + match["misclass"]) if tp + fp + match["misclass"] else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ious = match["matched_ious"]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "misclass": match["misclass"],
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(float(np.mean(ious)), 4) if ious else None,
        "median_matched_iou": round(float(np.median(ious)), 4) if ious else None,
        "matches_below_iou_0.7": len(match["low_iou"]),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "predictions").mkdir(parents=True)
    (OUT / "ground_truth").mkdir(parents=True)
    (OUT / "comparisons").mkdir(parents=True)
    (OUT / "error_analysis").mkdir(parents=True)
    (OUT / "validation").mkdir(parents=True)

    log("Verifying checkpoints...")
    checkpoint_info = {}
    for label, path in (("best", BEST), ("last", LAST)):
        if not path.is_file():
            raise FileNotFoundError(path)
        model = YOLO(str(path))
        info = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "task": model.task,
            "class_names": model.names,
            "parameters": int(sum(p.numel() for p in model.model.parameters())),
        }
        checkpoint_info[label] = info
        log(f"{label}.pt loaded: task={model.task}, classes={model.names}, params={info['parameters']:,}")

    if not (RUN_DIR / "training_metadata.json").is_file():
        checkpoint_info["training_metadata_json"] = "MISSING (train.py expected to write it)"
    else:
        checkpoint_info["training_metadata_json"] = "present"

    with open(OUT / "checkpoints.json", "w", encoding="utf-8") as handle:
        json.dump(checkpoint_info, handle, indent=2)

    log("Indexing validation split (test split is never touched)...")
    items = load_split()
    log(f"Validation images: {len(items)} | GT objects: {sum(len(it['gt']) for it in items)}")

    selected = choose_representative(items)
    log(f"Selected {len(selected)} representative images across categories:")
    for it in selected:
        log(f"  [{it['category']}] {it['name']} counts={dict(it['counts'])}")

    write_csv(
        OUT / "selected_images.csv",
        [
            {
                "category": it["category"],
                "image": it["image"].name,
                "label": it["label"].name,
                "width": it["width"],
                "height": it["height"],
                "gt_helmet": it["counts"].get(0, 0),
                "gt_head": it["counts"].get(1, 0),
                "gt_vest": it["counts"].get(2, 0),
                "gt_total": len(it["gt"]),
            }
            for it in selected
        ],
        ["category", "image", "label", "width", "height", "gt_helmet", "gt_head", "gt_vest", "gt_total"],
    )

    log(f"Running best.pt inference on selected images (conf={CONF}, iou={IOU_NMS})...")
    best_model = YOLO(str(BEST))
    paths = [str(it["image"]) for it in selected]
    predictions = best_model.predict(
        source=paths,
        conf=CONF,
        iou=IOU_NMS,
        imgsz=640,
        device=0,
        verbose=False,
        save=False,
    )
    pred_by_name = {Path(r.path).stem: r for r in predictions}

    per_image_rows = []
    class_totals = defaultdict(lambda: Counter())
    det_rows = []
    error_rows = []
    cross_totals = Counter()

    for it in selected:
        result = pred_by_name[it["name"]]
        pred_boxes = []
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            clss = result.boxes.cls.detach().cpu().numpy().astype(int)
            confs = result.boxes.conf.detach().cpu().numpy()
            for box, cls, conf in zip(xyxy, clss, confs):
                pred_boxes.append({"cls": int(cls), "conf": float(conf), "xyxy": [float(v) for v in box]})

        with Image.open(it["image"]) as im:
            original = im.convert("RGB").copy()

        gt_img = draw_boxes(original, it["gt"], f"GT: {it['name']}  ({len(it['gt'])} objects)", False)
        pred_img = draw_boxes(original, pred_boxes, f"best.pt: {it['name']}  ({len(pred_boxes)} detections)", True)
        gt_img.save(OUT / "ground_truth" / f"{it['name']}_gt.jpg", quality=92)
        pred_img.save(OUT / "predictions" / f"{it['name']}_pred.jpg", quality=92)
        side_by_side(gt_img, pred_img, OUT / "comparisons" / f"{it['name']}_compare.jpg")

        match = match_boxes(it["gt"], pred_boxes)
        summary = summarize(match)
        summary.update(
            {
                "image": it["name"],
                "category": it["category"],
                "gt_helmet": it["counts"].get(0, 0),
                "gt_head": it["counts"].get(1, 0),
                "gt_vest": it["counts"].get(2, 0),
                "det_helmet": sum(1 for b in pred_boxes if b["cls"] == 0),
                "det_head": sum(1 for b in pred_boxes if b["cls"] == 1),
                "det_vest": sum(1 for b in pred_boxes if b["cls"] == 2),
            }
        )
        per_image_rows.append(summary)

        for cls in (0, 1, 2):
            class_totals[cls]["gt"] += it["counts"].get(cls, 0)
            class_totals[cls]["det"] += sum(1 for b in pred_boxes if b["cls"] == cls)
        class_totals["_all"]["gt"] += len(it["gt"])
        class_totals["_all"]["det"] += len(pred_boxes)

        used_gt = set()
        for pred in sorted(pred_boxes, key=lambda b: b["conf"], reverse=True):
            best_same, best_same_iou = None, 0.0
            for gi, g in enumerate(it["gt"]):
                if gi in used_gt:
                    continue
                val = iou(pred["xyxy"], g["xyxy"])
                if g["cls"] == pred["cls"] and val > best_same_iou:
                    best_same, best_same_iou = gi, val
            if best_same is not None and best_same_iou >= IOU_MATCH:
                used_gt.add(best_same)
                status = "TP"
                gt_cls = it["gt"][best_same]["cls"]
                match_iou = best_same_iou
            else:
                best_any, best_any_iou = None, 0.0
                for gi, g in enumerate(it["gt"]):
                    if gi in used_gt:
                        continue
                    val = iou(pred["xyxy"], g["xyxy"])
                    if val > best_any_iou:
                        best_any, best_any_iou = gi, val
                if best_any is not None and best_any_iou >= IOU_MATCH:
                    used_gt.add(best_any)
                    status = "MISCLASS"
                    gt_cls = it["gt"][best_any]["cls"]
                    match_iou = best_any_iou
                    cross_totals[(NAMES[gt_cls], NAMES[pred["cls"]])] += 1
                else:
                    status = "FP"
                    gt_cls = -1
                    match_iou = 0.0
            det_rows.append(
                {
                    "image": it["name"],
                    "category": it["category"],
                    "status": status,
                    "pred_class": NAMES[pred["cls"]],
                    "conf": round(pred["conf"], 4),
                    "gt_class": NAMES.get(gt_cls, "background" if gt_cls == -1 else gt_cls),
                    "match_iou": round(match_iou, 4),
                    "x1": round(pred["xyxy"][0], 1),
                    "y1": round(pred["xyxy"][1], 1),
                    "x2": round(pred["xyxy"][2], 1),
                    "y2": round(pred["xyxy"][3], 1),
                    "box_w": round(pred["xyxy"][2] - pred["xyxy"][0], 1),
                    "box_h": round(pred["xyxy"][3] - pred["xyxy"][1], 1),
                }
            )

        for g in match["fn_boxes"]:
            error_rows.append(
                {
                    "image": it["name"],
                    "category": it["category"],
                    "error_type": "missed_detection",
                    "class": NAMES[g["cls"]],
                    "detail": "No matched prediction at IoU>=0.5",
                    "iou": "",
                }
            )
        for pair, count in match["misclass_pairs"].items():
            error_rows.append(
                {
                    "image": it["name"],
                    "category": it["category"],
                    "error_type": "misclassification",
                    "class": pair[0],
                    "detail": f"GT {pair[0]} predicted as {pair[1]} ({count}x)",
                    "iou": "",
                }
            )
        for low in match["low_iou"]:
            error_rows.append(
                {
                    "image": it["name"],
                    "category": it["category"],
                    "error_type": "poor_localization",
                    "class": NAMES[low["pred"]["cls"]],
                    "detail": f"Matched with IoU {low['iou']:.3f} (<{IOU_GOOD})",
                    "iou": round(low["iou"], 4),
                }
            )

    write_csv(
        OUT / "per_image_summary.csv",
        per_image_rows,
        [
            "image", "category", "gt_helmet", "gt_head", "gt_vest",
            "det_helmet", "det_head", "det_vest", "tp", "fp", "fn",
            "misclass", "precision", "recall", "f1", "mean_matched_iou",
            "median_matched_iou", "matches_below_iou_0.7",
        ],
    )
    write_csv(
        OUT / "detections.csv",
        det_rows,
        ["image", "category", "status", "pred_class", "conf", "gt_class", "match_iou",
         "x1", "y1", "x2", "y2", "box_w", "box_h"],
    )
    write_csv(
        OUT / "error_analysis" / "errors.csv",
        error_rows,
        ["image", "category", "error_type", "class", "detail", "iou"],
    )

    selected_summary = summarize(
        {
            "tp": sum(r["tp"] for r in per_image_rows),
            "fp": sum(r["fp"] for r in per_image_rows),
            "fn": sum(r["fn"] for r in per_image_rows),
            "misclass": sum(r["misclass"] for r in per_image_rows),
            "matched_ious": [],
            "low_iou": [],
        }
    )
    tp_ious = [float(r["match_iou"]) for r in det_rows if r["status"] == "TP"]
    selected_summary["mean_matched_iou"] = round(float(np.mean(tp_ious)), 4) if tp_ious else None
    selected_summary["median_matched_iou"] = round(float(np.median(tp_ious)), 4) if tp_ious else None
    selected_summary["matches_below_iou_0.7"] = sum(1 for v in tp_ious if v < IOU_GOOD)

    selected_per_class = {}
    for cls in (0, 1, 2):
        name = NAMES[cls]
        tp = sum(1 for r in det_rows if r["status"] == "TP" and r["pred_class"] == name)
        fp = sum(1 for r in det_rows if r["status"] == "FP" and r["pred_class"] == name)
        mis = sum(1 for r in det_rows if r["status"] == "MISCLASS" and r["pred_class"] == name)
        fn = sum(1 for e in error_rows if e["error_type"] == "missed_detection" and e["class"] == name)
        precision = tp / (tp + fp + mis) if tp + fp + mis else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        selected_per_class[name] = {
            "gt": sum(it["counts"].get(cls, 0) for it in selected),
            "tp": tp,
            "fp": fp,
            "misclassified_away": mis,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
    selected_summary["per_class"] = selected_per_class

    log("Running full validation-split evaluation at conf=0.001 for metric reproduction...")
    model_default = YOLO(str(BEST))
    default_dir = OUT / "validation" / "best_default"
    res_default = model_default.val(
        data=str(DATA_YAML),
        split="val",
        conf=0.001,
        iou=0.6,
        imgsz=640,
        device=0,
        project=str(OUT / "validation"),
        name="best_default",
        plots=True,
        save_json=False,
        verbose=False,
    )

    log("Running full validation-split evaluation at conf=0.25 for realistic confusion/PR...")
    model_conf = YOLO(str(BEST))
    conf_dir = OUT / "validation" / "best_conf025"
    res_conf = model_conf.val(
        data=str(DATA_YAML),
        split="val",
        conf=CONF,
        iou=0.6,
        imgsz=640,
        device=0,
        project=str(OUT / "validation"),
        name="best_conf025",
        plots=True,
        save_json=False,
        verbose=False,
    )

    def per_class_from_val(res) -> dict:
        box = res.box
        names = res.names
        idx = list(box.ap_class_index)
        all_ap = np.asarray(box.all_ap)
        out = {}
        for row, cls_idx in enumerate(idx):
            out[names[int(cls_idx)]] = {
                "mAP50": round(float(all_ap[row, 0]), 4),
                "mAP50-95": round(float(all_ap[row].mean()), 4),
                "precision": round(float(box.p[row]), 4),
                "recall": round(float(box.r[row]), 4),
            }
        return out

    default_per_class = per_class_from_val(res_default)
    conf_per_class = per_class_from_val(res_conf)

    confusion = np.asarray(res_conf.confusion_matrix.matrix)
    labels = [NAMES.get(i, str(i)) for i in range(3)] + ["background"]
    gt_counts = np.array(
        [sum(it["counts"].get(c, 0) for it in items) for c in (0, 1, 2)] + [0],
        dtype=float,
    )
    row_err = float(np.abs(confusion[:3, :].sum(axis=1) - gt_counts[:3]).sum())
    col_err = float(np.abs(confusion[:, :3].sum(axis=0) - gt_counts[:3]).sum())
    orientation = "rows=true, cols=predicted"
    if col_err < row_err:
        confusion = confusion.T
        orientation = "rows=predicted, cols=true (transposed for reading)"
    log(f"Confusion matrix orientation: {orientation} (row_err={row_err:.0f}, col_err={col_err:.0f})")
    confusion_rows = []
    for i, true_name in enumerate(labels):
        row = {"true": true_name}
        for j, pred_name in enumerate(labels):
            row[pred_name] = int(confusion[i, j])
        confusion_rows.append(row)
    write_csv(
        OUT / "validation" / "confusion_matrix_conf025.csv",
        confusion_rows,
        ["true"] + labels,
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=140)
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Validation confusion matrix (best.pt, conf={CONF})")
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            value = int(confusion[i, j])
            color = "white" if value > confusion.max() * 0.5 else "black"
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "validation" / "confusion_matrix_conf025.png")
    plt.close(fig)

    def overall_metrics(res) -> dict:
        box = res.box
        return {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50-95": round(float(box.map), 4),
        }

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(BEST),
        "checkpoints": checkpoint_info,
        "dataset": {
            "yaml": str(DATA_YAML),
            "split_used": "val",
            "test_split_used": False,
            "val_images": len(items),
            "val_gt_objects": {
                NAMES[c]: sum(it["counts"].get(c, 0) for it in items) for c in (0, 1, 2)
            },
        },
        "inference": {"conf": CONF, "iou_nms": IOU_NMS, "imgsz": 640, "device": 0},
        "selected_images": {
            "count": len(selected),
            "categories": dict(Counter(it["category"] for it in selected)),
            "names": [it["name"] for it in selected],
        },
        "selected_subset_error_analysis": {
            **selected_summary,
            "per_class_gt_det": {
                NAMES.get(k, k): dict(v) for k, v in class_totals.items()
            },
            "misclass_pairs_gt_to_pred": {
                f"{a}->{b}": n for (a, b), n in cross_totals.items()
            },
        },
        "full_val_conf_0_001": {
            "overall": overall_metrics(res_default),
            "per_class": default_per_class,
            "output_dir": str(default_dir),
        },
        "full_val_conf_0_25": {
            "overall": overall_metrics(res_conf),
            "per_class": conf_per_class,
            "output_dir": str(conf_dir),
            "confusion_matrix_csv": str(OUT / "validation" / "confusion_matrix_conf025.csv"),
            "confusion_matrix_orientation": orientation,
        },
        "notes": [
            "Only the validation split was used; the test split was never read.",
            "best.pt was loaded as-is; no training, fine-tuning, or model modification was performed.",
            "training_metadata.json is missing from the run directory even though train.py is designed to write it.",
            "The original confusion_matrix.png was produced at the default val conf (0.001), which makes the background column dominate; a conf=0.25 matrix is provided for realistic inspection.",
        ],
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    log("Done. Key outputs:")
    for p in (
        OUT / "summary.json",
        OUT / "selected_images.csv",
        OUT / "per_image_summary.csv",
        OUT / "detections.csv",
        OUT / "error_analysis" / "errors.csv",
        OUT / "comparisons",
        OUT / "validation" / "confusion_matrix_conf025.png",
    ):
        log(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
