"""Compare the baseline PPE model with the yolo11n architecture experiment."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    format_float,
    markdown_table,
    write_csv,
    write_json,
    write_text,
)

DEFAULT_BASELINE = (
    PROJECT_ROOT
    / "outputs"
    / "phase7_evaluation"
    / "error_analysis"
    / "error_summary.json"
)
DEFAULT_SECOND = (
    PROJECT_ROOT
    / "outputs"
    / "phase8_5_robustness"
    / "second_ppe"
    / "phase7_evaluation"
    / "error_analysis"
    / "error_summary.json"
)
DEFAULT_BASELINE_RESULTS = (
    PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe" / "results.csv"
)
DEFAULT_SECOND_RESULTS = (
    PROJECT_ROOT / "runs" / "site_sentinel" / "yolo11n_ppe" / "results.csv"
)
DEFAULT_TRAINING_SUMMARY = (
    PROJECT_ROOT
    / "outputs"
    / "phase8_5_robustness"
    / "second_ppe"
    / "training_summary.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "phase8_5_robustness"
    / "second_ppe"
    / "comparison"
)
COMPARISON_FIELDS = (
    "model",
    "variant",
    "confidence",
    "precision",
    "recall",
    "f1",
    "mAP50",
    "mAP50-95",
    "tp",
    "fp",
    "fn",
    "missed",
    "misclassified",
    "duplicate",
    "predictions",
    "inference_ms_per_image",
)
PER_CLASS_FIELDS = (
    "class",
    "baseline_precision",
    "second_precision",
    "precision_delta",
    "baseline_recall",
    "second_recall",
    "recall_delta",
    "baseline_f1",
    "second_f1",
    "f1_delta",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def last_training_row(path: Path) -> dict:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else {}


def metric(result: dict, key: str):
    return result.get(f"metrics/{key}(B)")


def operational_row(label: str, summary: dict) -> dict:
    overall = summary["operating_point_metrics"]["overall"]
    return {
        "model": label,
        "variant": "test_operational",
        "confidence": summary["operational_run"]["conf"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
        "mAP50": None,
        "mAP50-95": None,
        "tp": overall["tp"],
        "fp": overall["fp"],
        "fn": overall["fn"],
        "missed": overall["missed"],
        "misclassified": overall["misclassified"],
        "duplicate": summary["totals"]["duplicate"],
        "predictions": overall["predictions"],
        "inference_ms_per_image": summary["operational_run"][
            "speed_ms_per_image"
        ]["inference"],
    }


def standard_row(label: str, summary: dict) -> dict:
    standard = summary["standard_run"]
    results = standard["results_dict"]
    return {
        "model": label,
        "variant": "test_standard",
        "confidence": standard["conf"],
        "precision": metric(results, "precision"),
        "recall": metric(results, "recall"),
        "f1": None,
        "mAP50": metric(results, "mAP50"),
        "mAP50-95": metric(results, "mAP50-95"),
        "tp": None,
        "fp": None,
        "fn": None,
        "missed": None,
        "misclassified": None,
        "duplicate": None,
        "predictions": None,
        "inference_ms_per_image": standard["speed_ms_per_image"]["inference"],
    }


def class_rows(baseline: dict, second: dict) -> list[dict]:
    rows = []
    baseline_classes = baseline["operating_point_metrics"]
    second_classes = second["operating_point_metrics"]
    for class_name in ("helmet", "head", "vest"):
        base = baseline_classes[class_name]
        other = second_classes[class_name]
        rows.append(
            {
                "class": class_name,
                "baseline_precision": base["precision"],
                "second_precision": other["precision"],
                "precision_delta": other["precision"] - base["precision"],
                "baseline_recall": base["recall"],
                "second_recall": other["recall"],
                "recall_delta": other["recall"] - base["recall"],
                "baseline_f1": base["f1"],
                "second_f1": other["f1"],
                "f1_delta": other["f1"] - base["f1"],
            }
        )
    return rows


def delta_rows(baseline: dict, second: dict) -> list[dict]:
    rows = []

    def add(label: str, baseline_value, second_value, digits: int = 4) -> None:
        if baseline_value is None or second_value is None:
            delta = None
        else:
            delta = second_value - baseline_value
        rows.append(
            {
                "metric": label,
                "baseline": format_float(baseline_value, digits),
                "yolo11n": format_float(second_value, digits),
                "delta": (
                    f"{delta:+.{digits}f}" if delta is not None else ""
                ),
            }
        )

    base_standard = baseline["standard_run"]["results_dict"]
    second_standard = second["standard_run"]["results_dict"]
    base_overall = baseline["operating_point_metrics"]["overall"]
    second_overall = second["operating_point_metrics"]["overall"]

    add(
        "Standard precision",
        metric(base_standard, "precision"),
        metric(second_standard, "precision"),
    )
    add(
        "Standard recall",
        metric(base_standard, "recall"),
        metric(second_standard, "recall"),
    )
    add(
        "Standard mAP50",
        metric(base_standard, "mAP50"),
        metric(second_standard, "mAP50"),
    )
    add(
        "Standard mAP50-95",
        metric(base_standard, "mAP50-95"),
        metric(second_standard, "mAP50-95"),
    )
    add("Operational precision", base_overall["precision"], second_overall["precision"])
    add("Operational recall", base_overall["recall"], second_overall["recall"])
    add("Operational F1", base_overall["f1"], second_overall["f1"])
    add("True positives", base_overall["tp"], second_overall["tp"], 0)
    add("False positives", base_overall["fp"], second_overall["fp"], 0)
    add("False negatives", base_overall["fn"], second_overall["fn"], 0)
    add("Missed GT", base_overall["missed"], second_overall["missed"], 0)
    add(
        "Misclassified GT",
        base_overall["misclassified"],
        second_overall["misclassified"],
        0,
    )
    add(
        "Duplicate FP",
        baseline["totals"]["duplicate"],
        second["totals"]["duplicate"],
        0,
    )
    add(
        "Standard inference ms/image",
        baseline["standard_run"]["speed_ms_per_image"]["inference"],
        second["standard_run"]["speed_ms_per_image"]["inference"],
        2,
    )
    add(
        "Operational inference ms/image",
        baseline["operational_run"]["speed_ms_per_image"]["inference"],
        second["operational_run"]["speed_ms_per_image"]["inference"],
        2,
    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare baseline and yolo11n PPE checkpoints on the frozen test split."
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--second", type=Path, default=DEFAULT_SECOND)
    parser.add_argument(
        "--baseline-results", type=Path, default=DEFAULT_BASELINE_RESULTS
    )
    parser.add_argument(
        "--second-results", type=Path, default=DEFAULT_SECOND_RESULTS
    )
    parser.add_argument(
        "--training-summary", type=Path, default=DEFAULT_TRAINING_SUMMARY
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    baseline = load_json(args.baseline)
    second = load_json(args.second)
    training = load_json(args.training_summary)
    baseline_training = last_training_row(args.baseline_results)
    second_training = last_training_row(args.second_results)

    rows = [
        standard_row("yolov8n_baseline", baseline),
        standard_row("yolo11n", second),
        operational_row("yolov8n_baseline", baseline),
        operational_row("yolo11n", second),
    ]
    classes = class_rows(baseline, second)
    deltas = delta_rows(baseline, second)

    validation_rows = [
        {
            "model": "yolov8n_baseline",
            "epochs": len(list(csv.DictReader(args.baseline_results.open(encoding="utf-8-sig")))),
            "precision": baseline_training.get("metrics/precision(B)"),
            "recall": baseline_training.get("metrics/recall(B)"),
            "mAP50": baseline_training.get("metrics/mAP50(B)"),
            "mAP50-95": baseline_training.get("metrics/mAP50-95(B)"),
            "train_seconds": baseline_training.get("time"),
        },
        {
            "model": "yolo11n",
            "epochs": training["epochs_completed"],
            "precision": training["final_val"]["precision"],
            "recall": training["final_val"]["recall"],
            "mAP50": training["final_val"]["map50"],
            "mAP50-95": training["final_val"]["map50_95"],
            "train_seconds": second_training.get("time"),
        },
    ]

    summary = {
        "baseline_summary": str(args.baseline.resolve()),
        "second_summary": str(args.second.resolve()),
        "training_summary": str(args.training_summary.resolve()),
        "training_protocol": {
            "epochs": training["epochs"],
            "batch": training["batch"],
            "imgsz": training["imgsz"],
            "seed": training["seed"],
            "optimizer": training["optimizer"],
            "lr0": training["lr0"],
            "deterministic": training["deterministic"],
            "amp": training["amp"],
        },
        "validation_final_epoch": validation_rows,
        "test_rows": rows,
        "per_class_operational": classes,
        "deltas": deltas,
        "decision": {
            "replace_baseline": False,
            "reason": (
                "yolo11n does not improve the frozen-test operational F1, "
                "recall, or mAP; it also increases duplicate false positives."
            ),
        },
        "notes": [
            "The test split was evaluated only after both checkpoints were fixed.",
            "No threshold tuning or model selection used the test split.",
            "Single seed and 10 epochs limit architecture conclusions.",
            "Phase 8 video accuracy is not measured by this comparison.",
        ],
    }

    write_csv(args.output / "model_comparison.csv", rows, COMPARISON_FIELDS)
    write_csv(args.output / "per_class_comparison.csv", classes, PER_CLASS_FIELDS)
    write_json(args.output / "comparison.json", summary)

    validation_table = [
        {
            "model": row["model"],
            "epochs": row["epochs"],
            "precision": format_float(row["precision"]),
            "recall": format_float(row["recall"]),
            "mAP50": format_float(row["mAP50"]),
            "mAP50-95": format_float(row["mAP50-95"]),
            "train_seconds": format_float(row["train_seconds"], 1),
        }
        for row in validation_rows
    ]
    test_table = [
        {
            "variant": "standard (0.001)" if row["variant"] == "test_standard" else "operational (0.25)",
            "model": row["model"],
            "precision": format_float(row["precision"]),
            "recall": format_float(row["recall"]),
            "f1": format_float(row["f1"]),
            "mAP50": format_float(row["mAP50"]),
            "mAP50-95": format_float(row["mAP50-95"]),
            "tp": row["tp"] if row["tp"] is not None else "",
            "fp": row["fp"] if row["fp"] is not None else "",
            "fn": row["fn"] if row["fn"] is not None else "",
            "duplicate": row["duplicate"] if row["duplicate"] is not None else "",
        }
        for row in rows
    ]
    class_table = [
        {
            "class": row["class"],
            "baseline_P": format_float(row["baseline_precision"]),
            "yolo11n_P": format_float(row["second_precision"]),
            "P_delta": f"{row['precision_delta']:+.4f}",
            "baseline_R": format_float(row["baseline_recall"]),
            "yolo11n_R": format_float(row["second_recall"]),
            "R_delta": f"{row['recall_delta']:+.4f}",
            "baseline_F1": format_float(row["baseline_f1"]),
            "yolo11n_F1": format_float(row["second_f1"]),
            "F1_delta": f"{row['f1_delta']:+.4f}",
        }
        for row in classes
    ]

    report = [
        "# Phase 8.5 - Second PPE Model Comparison",
        "",
        "Status: frozen-test comparison. No Phase 8 video accuracy is claimed.",
        "",
        "## 1. Question",
        "",
        "Does a newer small YOLO architecture improve the PPE checkpoint under the frozen Phase 7 protocol?",
        "",
        "## 2. Protocol",
        "",
        f"- Second model: `{training['model']}` initialized from COCO weights.",
        f"- Training data: `{training['data']}`.",
        f"- Epochs: {training['epochs']}; batch: {training['batch']}; image size: {training['imgsz']}; seed: {training['seed']}.",
        f"- Optimizer: {training['optimizer']}; initial LR: {training['lr0']}; deterministic: {training['deterministic']}; AMP: {training['amp']}.",
        "- The Phase 7 test split was run only after training finished; it was not used for model selection or threshold tuning.",
        "- The baseline checkpoint was preserved at `runs/site_sentinel/yolov8n_ppe/weights/best.pt`.",
        "",
        "## 3. Validation, final epoch",
        "",
        markdown_table(
            validation_table,
            [
                "model",
                "epochs",
                "precision",
                "recall",
                "mAP50",
                "mAP50-95",
                "train_seconds",
            ],
        ),
        "",
        "Validation values are descriptive because this experiment used one seed and the final epoch.",
        "",
        "## 4. Frozen test metrics",
        "",
        markdown_table(
            test_table,
            [
                "variant",
                "model",
                "precision",
                "recall",
                "f1",
                "mAP50",
                "mAP50-95",
                "tp",
                "fp",
                "fn",
                "duplicate",
            ],
        ),
        "",
        "Standard metrics use Ultralytics `conf=0.001`; operational metrics use fixed `conf=0.25` with IoU `0.5` matching.",
        "",
        "## 5. Paired deltas",
        "",
        markdown_table(deltas, ["metric", "baseline", "yolo11n", "delta"]),
        "",
        "## 6. Operational per-class",
        "",
        markdown_table(
            class_table,
            [
                "class",
                "baseline_P",
                "yolo11n_P",
                "P_delta",
                "baseline_R",
                "yolo11n_R",
                "R_delta",
                "baseline_F1",
                "yolo11n_F1",
                "F1_delta",
            ],
        ),
        "",
        "## 7. Decision",
        "",
        "- Do not replace the baseline `yolov8n` PPE checkpoint with `yolo11n` on this evidence.",
        "- `yolo11n` raises standard precision slightly but loses standard recall and mAP.",
        "- At the operational threshold it lowers precision, recall, and F1.",
        "- It increases duplicate false positives from 233 to 305 and total false positives from 1,724 to 1,752.",
        "- The head class improves slightly; helmet and vest do not.",
        "",
        "## 8. Limits",
        "",
        "- One seed, one architecture, and 10 epochs mean this is a screening result, not a broad architecture conclusion.",
        "- The training and test domain is still photography-heavy, not CCTV or night video.",
        "- Phase 8 alert quality remains unmeasured until the annotation pack is completed.",
        "",
        "## 9. Reproduce",
        "",
        "```powershell",
        "& .venv\\Scripts\\python.exe scripts\\phase8_5_second_model_comparison.py",
        "```",
        "",
    ]
    write_text(args.output / "REPORT.md", "\n".join(report))
    print(f"Wrote {args.output / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
