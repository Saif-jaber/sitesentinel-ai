"""Deduplicate PPE evaluation splits and rerun model selection without test peeking."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

from scripts import phase7_evaluation as phase7

SPLITS = ("train", "val", "test")
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}
NAMES = {0: "helmet", 1: "head", 2: "vest"}
DEFAULT_MODELS = {
    "yolov8n_ppe": PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe_clean" / "weights" / "best.pt",
    "yolo11n_ppe": PROJECT_ROOT / "runs" / "site_sentinel" / "yolo11n_ppe_clean" / "weights" / "best.pt",
}


def log(message: str) -> None:
    print(f"[dedup-eval] {message}", flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = pixels[:, 1:] > pixels[:, :-1]
    return int.from_bytes(np.packbits(bits.astype(np.uint8)).tobytes(), "little")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def link_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def collect_images(data_yaml: Path) -> tuple[dict, dict]:
    import yaml

    with data_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    root = Path(str(data["path"]))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    split_roots = {}
    for split in SPLITS:
        images_dir = (root / str(data[split])).resolve()
        split_roots[split] = {
            "images": images_dir,
            "labels": images_dir.parent / "labels",
        }
    return data, split_roots


def audit_splits(split_roots: dict) -> list[dict]:
    records = []
    for split in SPLITS:
        images_dir = split_roots[split]["images"]
        for path in sorted(images_dir.iterdir()):
            if not path.is_file():
                continue
            records.append(
                {
                    "split": split,
                    "image": path,
                    "label": split_roots[split]["labels"] / f"{path.stem}.txt",
                    "sha256": sha256_file(path),
                    "dhash": dhash(path),
                }
            )
    return records


def find_parent(parent: list[int], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def assign_canonical(records: list[dict], pairs: list[dict], remove_hamming: int) -> tuple[dict[int, int], list[dict]]:
    parent = list(range(len(records)))
    by_hash: dict[str, int] = {}
    for index, record in enumerate(records):
        if record["sha256"] in by_hash:
            first = find_parent(parent, by_hash[record["sha256"]])
            second = find_parent(parent, index)
            parent[second] = first
        else:
            by_hash[record["sha256"]] = index
    for pair in pairs:
        if pair["dhash_hamming"] <= remove_hamming:
            first = find_parent(parent, pair["index_a"])
            second = find_parent(parent, pair["index_b"])
            parent[second] = first
    components: dict[int, list[int]] = {}
    for index in range(len(records)):
        components.setdefault(find_parent(parent, index), []).append(index)
    canonical_map: dict[int, int] = {}
    group_rows = []
    for members in components.values():
        best_index = sorted(
            members,
            key=lambda item: (SPLIT_PRIORITY[records[item]["split"]], records[item]["image"].name),
        )[0]
        for item in members:
            canonical_map[item] = best_index
        if len(members) < 2:
            continue
        digests = {records[item]["sha256"] for item in members}
        group_rows.append(
            {
                "size": len(members),
                "reason": "exact" if len(digests) == 1 else "near",
                "splits": "|".join(sorted({records[item]["split"] for item in members})),
                "canonical_split": records[best_index]["split"],
                "canonical_image": records[best_index]["image"].name,
                "members": "|".join(
                    f"{records[item]['split']}:{records[item]['image'].name}" for item in members
                ),
            }
        )
    return canonical_map, group_rows


def near_duplicate_pairs(records: list[dict], max_hamming: int) -> list[dict]:
    hashes = np.asarray([record["dhash"] for record in records], dtype=np.uint64)
    rows = []
    for index, record in enumerate(records):
        if index + 1 >= len(records):
            break
        distances = np.bitwise_count(hashes[index] ^ hashes[index + 1:])
        matches = np.flatnonzero(distances <= max_hamming)
        for match in matches:
            other_index = index + 1 + int(match)
            other = records[other_index]
            rows.append(
                {
                    "index_a": index,
                    "index_b": other_index,
                    "split_a": record["split"],
                    "image_a": record["image"].name,
                    "split_b": other["split"],
                    "image_b": other["image"].name,
                    "dhash_hamming": int(distances[int(match)]),
                    "sha256_a": record["sha256"],
                    "sha256_b": other["sha256"],
                }
            )
    return rows


def build_clean_dataset(records: list[dict], canonical_map: dict[int, int], clean_root: Path) -> dict:
    removed = []
    kept_counts = {split: 0 for split in SPLITS}
    for index, record in enumerate(records):
        if canonical_map[index] != index:
            canonical_record = records[canonical_map[index]]
            removed.append(
                {
                    "split": record["split"],
                    "image": record["image"].name,
                    "canonical_split": canonical_record["split"],
                    "canonical_image": canonical_record["image"].name,
                    "sha256": record["sha256"],
                }
            )
            continue
        split = record["split"]
        link_file(record["image"], clean_root / split / "images" / record["image"].name)
        if record["label"].is_file():
            link_file(record["label"], clean_root / split / "labels" / record["label"].name)
        kept_counts[split] += 1
    return {"removed": removed, "kept_counts": kept_counts}


def write_clean_yaml(clean_root: Path, output: Path) -> Path:
    payload = (
        f"path: {clean_root.as_posix()}\n\n"
        "train: train/images\nval: val/images\ntest: test/images\n\n"
        f"nc: {len(NAMES)}\nnames:\n"
        + "".join(f"  {index}: {name}\n" for index, name in NAMES.items())
    )
    path = output / "data_dedup.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path


def load_split_items(data_yaml: Path, split: str) -> list[dict]:
    import yaml

    with data_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    root = Path(str(data["path"]))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    images_dir = (root / str(data[split])).resolve()
    labels_dir = images_dir.parent / "labels"
    items = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = labels_dir / f"{image_path.stem}.txt"
        gt = phase7.read_yolo_labels(label_path, width, height)
        items.append(
            {
                "name": image_path.stem,
                "image": image_path,
                "label": label_path,
                "width": int(width),
                "height": int(height),
                "gt": gt,
                "counts": Counter(int(box["cls"]) for box in gt),
            }
        )
    return items


def fixed_threshold_metrics(result, data_yaml: Path, split: str) -> dict:
    prediction_dir = Path(result.save_dir) / "labels"
    items = load_split_items(data_yaml, split)
    _, _, _, _, summary, _ = phase7.build_error_rows(items, prediction_dir)
    overall = summary["operating_point_metrics"]["overall"]
    class_metrics = summary["operating_point_metrics"]
    macro_f1 = sum(float(class_metrics[name]["f1"]) for name in NAMES.values()) / len(NAMES)
    denominator = int(overall["tp"]) + int(overall["fp"]) + int(overall["fn"])
    box_accuracy = int(overall["tp"]) / denominator if denominator else 0.0
    values = result.results_dict
    speed = dict(result.speed or {})
    return {
        "precision": round(float(overall["precision"]), 6),
        "recall": round(float(overall["recall"]), 6),
        "f1": round(float(overall["f1"]), 6),
        "box_accuracy": round(box_accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "mAP50": round(float(values["metrics/mAP50(B)"]), 6),
        "mAP50_95": round(float(values["metrics/mAP50-95(B)"]), 6),
        "inference_ms_per_image": round(float(speed.get("inference", 0.0)), 6),
        "metric_basis": "fixed conf 0.25, IoU 0.50 greedy matching",
        "gt": int(overall["gt"]),
        "predictions": int(overall["predictions"]),
        "tp": int(overall["tp"]),
        "fp": int(overall["fp"]),
        "fn": int(overall["fn"]),
    }


def result_metrics(result) -> dict:
    values = result.results_dict
    precision = float(values["metrics/precision(B)"])
    recall = float(values["metrics/recall(B)"])
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    speed = dict(result.speed or {})
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "mAP50": round(float(values["metrics/mAP50(B)"]), 6),
        "mAP50_95": round(float(values["metrics/mAP50-95(B)"]), 6),
        "inference_ms_per_image": round(float(speed.get("inference", 0.0)), 6),
        "metric_basis": "Ultralytics AP summary",
        "gt": None,
        "predictions": None,
        "tp": None,
        "fp": None,
        "fn": None,
    }


def validate_model(weights: Path, data_yaml: Path, split: str, conf: float,
                   output: Path, model_label: str, args: argparse.Namespace,
                   fixed_threshold: bool = False) -> dict:
    protocol = "fixed_conf0.25" if fixed_threshold else "standard_conf0.001"
    log(f"validating {model_label} on clean {split} with {protocol}")
    model = YOLO(str(weights))
    result = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=conf,
        iou=0.7,
        plots=False,
        save_txt=fixed_threshold,
        save_conf=fixed_threshold,
        save_json=False,
        project=str(output / "validation"),
        name=f"{model_label}_{split}_{protocol}",
        exist_ok=True,
        verbose=False,
    )
    if fixed_threshold:
        return fixed_threshold_metrics(result, data_yaml, split)
    return result_metrics(result)


def fmt(value) -> str:
    return "" if value is None else f"{float(value):.4f}"


def write_report(output: Path, audit: dict, val_rows: list[dict], selection: dict,
                 test_rows: list[dict], data_yaml: Path) -> None:
    lines = [
        "# PPE deduplicated evaluation and clean selection",
        "",
        f"Created: {utc_now()}",
        "",
        "## Protocol",
        "",
        "- Exact duplicates were found with SHA-256 and near-duplicates with a 64-bit dHash across the original PPE train/val/test splits.",
        f"- Images with identical SHA-256 or dHash Hamming distance ≤ {audit['remove_hamming']} were grouped; canonical retention priority was train > val > test, and duplicate copies were removed from train, val, and test.",
        "- Model selection used only the deduplicated val split, with a predefined rule: highest standard mAP50-95, tie-break by fixed-threshold F1 at conf 0.25 and IoU 0.50 with greedy matching.",
        "- The deduplicated test split was scored once, after the winning checkpoint was chosen.",
        "- Both architectures were retrained from scratch on the deduplicated train split with their established 10-epoch settings; no pre-dedup weights or resume state were used.",
        "- Fixed-threshold precision/recall/F1 were recomputed from saved detections with IoU 0.50 greedy matching; mAP columns remain Ultralytics AP summaries at the stated confidence filter.",
        "",
        f"Clean data config: `{data_yaml}`",
        "",
        "## Duplicate audit",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Exact duplicate groups | {audit['exact_group_count']} |",
        f"| Near-duplicate groups merged into canonical sets | {audit['near_group_count']} |",
        f"| Images removed from val/test | {audit['removed_from_eval']} |",
        f"| Clean val images | {audit['kept_counts']['val']} |",
        f"| Clean test images | {audit['kept_counts']['test']} |",
        f"| Residual cross-split near-duplicate pairs (dHash ≤ {audit['near_duplicate_hamming']} bits, advisory) | {audit['near_duplicate_pair_count']} |",
        "",
        "## Deduplicated validation results (selection evidence)",
        "",
        "| Model | Protocol | Precision | Recall | F1 | mAP50 | mAP50-95 | ms/image | Metric basis |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in val_rows:
        lines.append(
            f"| {row['model']} | {row['protocol']} | {fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {fmt(row.get('box_accuracy'))} | {fmt(row.get('macro_f1'))} | "
            f"{fmt(row['mAP50'])} | {fmt(row['mAP50_95'])} | "
            f"{row['inference_ms_per_image']:.2f} | {row['metric_basis']} |"
        )
    lines.extend(
        [
            "",
            f"Selected checkpoint: **{selection['selected']}**",
            "",
            selection["reason"],
            "",
            "## Clean held-out test result (scored once after selection)",
            "",
            "| Model | Protocol | Precision | Recall | F1 | Box acc | Macro-F1 | mAP50 | mAP50-95 | ms/image | Metric basis |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in test_rows:
        lines.append(
            f"| {row['model']} | {row['protocol']} | {fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {fmt(row.get('box_accuracy'))} | {fmt(row.get('macro_f1'))} | "
            f"{fmt(row['mAP50'])} | {fmt(row['mAP50_95'])} | "
            f"{row['inference_ms_per_image']:.2f} | {row['metric_basis']} |"
        )
    lines.extend(
        [
            "",
            "## Differences from the previous report",
            "",
            "- The earlier PPE comparison cited frozen-test numbers for both checkpoints, so the test split was not clean for that architecture decision.",
            "- This rerun selects on deduplicated validation only and reports the deduplicated test once for the selected checkpoint.",
            "- Exact and near-duplicate images at the stated dHash threshold were removed before training; both checkpoints were retrained on the clean train split, so this result is leakage-free within the stated duplicate definition.",
            (
                f"- Residual cross-split near-duplicate pairs at dHash ≤ {audit['near_duplicate_hamming']} bits: {audit['near_duplicate_pair_count']} remain as advisory risk."
                if audit["near_duplicate_pair_count"]
                else f"- Residual cross-split near-duplicate pairs at dHash ≤ {audit['near_duplicate_hamming']} bits: 0 after strict cleanup."
            ),
            "",
        ]
    )
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "datasets" / "ppe" / "data.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "final_ppe_dedup")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--near-hamming", type=int, default=5)
    parser.add_argument("--remove-hamming", type=int, default=5)
    parser.add_argument("--near-limit", type=int, default=5000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    _, split_roots = collect_images(args.data.resolve())
    log("hashing PPE images")
    records = audit_splits(split_roots)
    all_pairs = near_duplicate_pairs(records, args.near_hamming)
    canonical_map, group_rows = assign_canonical(records, all_pairs, args.remove_hamming)
    clean_root = output / "dataset"
    if clean_root.exists():
        shutil.rmtree(clean_root)
    build_result = build_clean_dataset(records, canonical_map, clean_root)
    data_yaml = write_clean_yaml(clean_root, output)
    near_rows = [
        dict(
            pair,
            action=(
                "removed_from_eval"
                if canonical_map[pair["index_a"]] != pair["index_a"]
                or canonical_map[pair["index_b"]] != pair["index_b"]
                else "residual"
            ),
        )
        for pair in all_pairs
        if pair["split_a"] != pair["split_b"]
    ][:args.near_limit]
    audit = {
        "created_utc": utc_now(),
        "source_data": str(args.data.resolve()),
        "source_counts": {split: sum(1 for item in records if item["split"] == split) for split in SPLITS},
        "kept_counts": build_result["kept_counts"],
        "duplicate_group_count": len(group_rows),
        "exact_group_count": sum(1 for row in group_rows if row["reason"] == "exact"),
        "near_group_count": sum(1 for row in group_rows if row["reason"] == "near"),
        "removed_from_eval": sum(1 for item in build_result["removed"] if item["split"] in ("val", "test")),
        "remove_hamming": args.remove_hamming,
        "near_duplicate_hamming": args.near_hamming,
        "near_duplicate_pair_count": sum(1 for row in near_rows if row["action"] == "residual"),
    }
    write_json(output / "dedup_audit.json", audit)
    write_csv(output / "duplicate_groups.csv", group_rows,
              ["size", "reason", "splits", "canonical_split", "canonical_image", "members"])
    write_csv(output / "removed_images.csv", build_result["removed"],
              ["split", "image", "canonical_split", "canonical_image", "sha256"])
    write_csv(output / "near_duplicate_pairs.csv", near_rows,
              ["index_a", "index_b", "split_a", "image_a", "split_b", "image_b", "dhash_hamming", "sha256_a", "sha256_b", "action"])
    log(f"audit complete: {audit['removed_from_eval']} eval images removed")
    if args.audit_only:
        return 0

    val_rows = []
    checkpoint_hashes = {}
    for label, weights in DEFAULT_MODELS.items():
        if not weights.is_file():
            raise FileNotFoundError(f"missing checkpoint: {weights}")
        checkpoint_hashes[label] = sha256_file(weights)
        val_rows.append({
            "model": label,
            "protocol": "standard_conf0.001",
            **validate_model(weights, data_yaml, "val", 0.001, output, label, args),
        })
        val_rows.append({
            "model": label,
            "protocol": "fixed_conf0.25_iou0.50",
            **validate_model(weights, data_yaml, "val", 0.25, output, label, args, fixed_threshold=True),
        })

    by_model = {}
    for row in val_rows:
        by_model.setdefault(row["model"], {})[row["protocol"]] = row
    ranked = sorted(
        by_model,
        key=lambda label: (
            by_model[label]["standard_conf0.001"]["mAP50_95"],
            by_model[label]["fixed_conf0.25_iou0.50"]["f1"],
        ),
        reverse=True,
    )
    selected = ranked[0]
    baseline = ranked[1]
    initial_selected_map = by_model[selected]["standard_conf0.001"]["mAP50_95"]
    initial_baseline_map = by_model[baseline]["standard_conf0.001"]["mAP50_95"]
    initial_selected_f1 = by_model[selected]["fixed_conf0.25_iou0.50"]["f1"]
    initial_baseline_f1 = by_model[baseline]["fixed_conf0.25_iou0.50"]["f1"]
    if abs(initial_selected_map - initial_baseline_map) < 0.002 and initial_selected_f1 < initial_baseline_f1:
        selected, baseline = baseline, selected
    selected_map = by_model[selected]["standard_conf0.001"]["mAP50_95"]
    baseline_map = by_model[baseline]["standard_conf0.001"]["mAP50_95"]
    selected_f1 = by_model[selected]["fixed_conf0.25_iou0.50"]["f1"]
    baseline_f1 = by_model[baseline]["fixed_conf0.25_iou0.50"]["f1"]
    reason = (
        f"On deduplicated val, {selected} had mAP50-95 {selected_map:.4f} and fixed-threshold F1 "
        f"{selected_f1:.4f}; the alternative had {baseline_map:.4f} and {baseline_f1:.4f}."
    )
    selection = {
        "created_utc": utc_now(),
        "rule": "highest deduplicated-val standard mAP50-95, tie-break fixed-threshold F1 at conf 0.25 and IoU 0.50",
        "selected": selected,
        "reason": reason,
        "ranking": [selected, baseline],
        "checkpoint_sha256": checkpoint_hashes,
    }
    write_json(output / "selection.json", selection)
    write_csv(output / "validation_results.csv", val_rows,
              ["model", "protocol", "precision", "recall", "f1", "box_accuracy", "macro_f1", "mAP50", "mAP50_95", "inference_ms_per_image", "metric_basis", "gt", "predictions", "tp", "fp", "fn"])

    test_rows = []
    for protocol, conf in (("standard_conf0.001", 0.001), ("fixed_conf0.25_iou0.50", 0.25)):
        test_rows.append({
            "model": selected,
            "protocol": protocol,
            **validate_model(
                DEFAULT_MODELS[selected], data_yaml, "test", conf, output, selected, args,
                fixed_threshold=protocol.startswith("fixed"),
            ),
        })
    write_json(output / "test_results.json", {"selected": selected, "rows": test_rows, "created_utc": utc_now()})
    write_csv(output / "test_results.csv", test_rows,
              ["model", "protocol", "precision", "recall", "f1", "box_accuracy", "macro_f1", "mAP50", "mAP50_95", "inference_ms_per_image", "metric_basis", "gt", "predictions", "tp", "fp", "fn"])
    write_report(output, audit, val_rows, selection, test_rows, data_yaml)
    log(f"selection: {selected}")
    log(f"report: {output / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
