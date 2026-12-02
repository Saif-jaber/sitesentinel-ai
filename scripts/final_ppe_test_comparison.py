"""Consolidate the PPE test-split comparison for the final report.

Both PPE checkpoints (``yolov8n_ppe`` baseline and ``yolo11n_ppe``) were already
evaluated on the same frozen PPE test split in Phase 7 / Phase 8.5. This script
does not retrain or re-infer; it reads the saved comparison artifacts, adds the
macro-F1 and box-level accuracy that the report was missing, and writes a single
table next to the person ``test_frozen`` results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    PROJECT_ROOT
    / "outputs"
    / "phase8_5_robustness"
    / "second_ppe"
    / "comparison"
    / "comparison.json"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_test_evaluation"


def f1_score(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or (precision + recall) <= 0:
        return None
    return 2.0 * precision * recall / (precision + recall)


def main() -> int:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    per_class = payload["per_class_operational"]
    rows = []
    for row in payload["test_rows"]:
        precision = row["precision"]
        recall = row["recall"]
        f1 = row["f1"] or f1_score(precision, recall)
        accuracy = None
        macro_f1 = None
        if row["tp"] is not None:
            denominator = row["tp"] + row["fp"] + row["fn"]
            accuracy = row["tp"] / denominator if denominator else None
            is_baseline = row["model"].startswith("yolov8n")
            macro_f1 = sum(
                item["baseline_f1"] if is_baseline else item["second_f1"]
                for item in per_class
            ) / len(per_class)
        rows.append(
            {
                "model": row["model"],
                "variant": row["variant"],
                "confidence": row["confidence"],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mAP50": row["mAP50"],
                "mAP50-95": row["mAP50-95"],
                "macro_f1": macro_f1,
                "accuracy": accuracy,
                "tp": row["tp"],
                "fp": row["fp"],
                "fn": row["fn"],
                "duplicate": row["duplicate"],
                "inference_ms_per_image": row["inference_ms_per_image"],
            }
        )
    rows.sort(key=lambda item: (item["variant"], item["model"]))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with (OUTPUT_DIR / "ppe_test_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    per_class_rows = []
    for item in per_class:
        per_class_rows.append(
            {
                "class": item["class"],
                "baseline_precision": item["baseline_precision"],
                "baseline_recall": item["baseline_recall"],
                "baseline_f1": item["baseline_f1"],
                "yolo11n_precision": item["second_precision"],
                "yolo11n_recall": item["second_recall"],
                "yolo11n_f1": item["second_f1"],
            }
        )
    with (OUTPUT_DIR / "ppe_per_class_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)
    def fmt_metric(value):
        return "" if value is None else f"{value:.4f}"

    lines = [
        "PPE test-split comparison",
        "",
        "Both checkpoints were trained on the same PPE training split and scored on "
        "the same frozen test split of 2,751 images. The standard runs use "
        "confidence 0.001. The operational runs use the pipeline confidence 0.25 "
        "with greedy matching at IoU 0.50.",
        "",
        "Localisation matters here and the detector has a background class, so "
        "detection metrics are used instead of classification accuracy. Macro-F1 "
        "is the unweighted mean of the helmet, head, and vest F1 scores. Box "
        "accuracy is TP divided by TP plus FP plus FN, and is included mainly "
        "because the marking scheme asks for it.",
        "",
    ]
    for row in rows:
        values = [
            ("precision", fmt_metric(row["precision"])),
            ("recall", fmt_metric(row["recall"])),
            ("F1", fmt_metric(row["f1"])),
            ("mAP50", fmt_metric(row["mAP50"])),
            ("mAP50-95", fmt_metric(row["mAP50-95"])),
            ("macro-F1", fmt_metric(row["macro_f1"])),
            ("box accuracy", fmt_metric(row["accuracy"])),
        ]
        parts = [f"{value} {label}" for label, value in values if value]
        if len(parts) > 1:
            joined = ", ".join(parts[:-1]) + ", and " + parts[-1]
        else:
            joined = parts[0]
        variant = row["variant"].replace("test_", "")
        lines.append(
            f"On the {variant} run at confidence {row['confidence']}, "
            f"{row['model']} scored {joined}."
        )
        lines.append("")
    lines.extend(
        [
            "The baseline yolov8n_ppe checkpoint is kept. yolo11n_ppe is faster, "
            "but it does not improve standard mAP, operational F1, recall, or "
            "duplicate false positives.",
            "",
            "These are detector scores on labelled PPE boxes. They are not "
            "end-to-end violation accuracy on the unlabelled independent videos.",
            "",
        ]
    )
    (OUTPUT_DIR / "PPE_TEST_COMPARISON.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
