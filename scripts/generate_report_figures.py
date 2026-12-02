from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
INK = "#14213d"
MUTED = "#5b6472"
GRID = "#d9dee7"
TEAL = "#0f766e"
AMBER = "#d97706"
BLUE = "#2563eb"
RED = "#b91c1c"
GREEN = "#15803d"
PURPLE = "#6d28d9"
SLATE = "#334155"
PALE = "#f4f6f8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    }
)


def read_yolo(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            rows.append(
                (
                    int(float(parts[0])),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
            )
        except ValueError:
            continue
    return rows


def count_split(images_dir: Path, labels_dir: Path, names: dict[int, str]) -> dict:
    images = [p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXT]
    by_class: Counter[str] = Counter()
    total = 0
    for label in labels_dir.glob("*.txt"):
        for cls, *_ in read_yolo(label):
            if cls in names:
                by_class[names[cls]] += 1
                total += 1
    return {"images": len(images), "boxes": total, "by_class": dict(by_class)}


def style_ax(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def bar_labels(ax, bars, fmt: str = "{:.0f}", color: str = INK, offset: float = 3) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.annotate(
            fmt.format(value),
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=color,
        )


def save(fig, name: str, dpi: int = 220) -> None:
    fig.savefig(OUT / name, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {name}")


def ppe_stats() -> dict:
    names = {0: "helmet", 1: "head", 2: "vest"}
    return {
        split: count_split(
            ROOT / "datasets" / "ppe" / split / "images",
            ROOT / "datasets" / "ppe" / split / "labels",
            names,
        )
        for split in ("train", "val", "test")
    }


def person_stats() -> dict:
    names = {0: "person"}
    return {
        split: count_split(
            ROOT / "datasets" / "construction_person_clean_v1" / "images" / split,
            ROOT / "datasets" / "construction_person_clean_v1" / "labels" / split,
            names,
        )
        for split in ("train", "val", "test")
    }


def choose_pairs(images_dir: Path, labels_dir: Path, min_boxes: int, n: int) -> list:
    pairs = []
    for image in sorted(images_dir.iterdir()):
        if image.suffix.lower() not in IMG_EXT:
            continue
        label = labels_dir / f"{image.stem}.txt"
        if not label.is_file():
            continue
        if len(read_yolo(label)) >= min_boxes:
            pairs.append((image, label))
    if len(pairs) <= n:
        return pairs
    indices = np.linspace(0, len(pairs) - 1, n).astype(int)
    return [pairs[i] for i in indices]


def draw_annotated(ax, image_path: Path, label_path: Path, names: dict[int, str], colors: dict[int, str]) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    ax.imshow(image)
    for cls, cx, cy, bw, bh in read_yolo(label_path):
        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height
        color = colors.get(cls, TEAL)
        ax.add_patch(
            Rectangle(
                (x1, y1),
                max(1, x2 - x1),
                max(1, y2 - y1),
                fill=False,
                edgecolor=color,
                linewidth=2.1,
            )
        )
        ax.text(
            x1,
            max(y1 - 4, 10),
            names.get(cls, str(cls)),
            fontsize=6.8,
            fontweight="bold",
            color="white",
            va="bottom",
            ha="left",
            bbox=dict(facecolor=color, edgecolor="none", pad=1.2, alpha=0.92),
        )
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")


def annotated_grid(pairs: list, names: dict[int, str], colors: dict[int, str], title: str, out_name: str) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 8.2))
    for ax, (image_path, label_path) in zip(axes.ravel(), pairs):
        draw_annotated(ax, image_path, label_path, names, colors)
    for ax in axes.ravel()[len(pairs):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.015,
        "Boxes are rendered from the dataset YOLO labels; colours identify classes. Images are shown at source aspect ratio.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    save(fig, out_name)


def collect_heights(labels_dirs: list[Path], names: dict[int, str]) -> dict[str, list[float]]:
    data = {name: [] for name in names.values()}
    for labels_dir in labels_dirs:
        for label in labels_dir.glob("*.txt"):
            for cls, _, _, _, bh in read_yolo(label):
                if cls in names:
                    data[names[cls]].append(bh * 100.0)
    return data


def find_result(summary: list[dict], model: str, imgsz: int, split: str = "val_hard") -> dict:
    for row in summary:
        if row.get("model") == model and int(row.get("imgsz")) == imgsz and row.get("split") == split:
            return row
    raise KeyError((model, imgsz, split))


def add_panel_label(ax, text: str) -> None:
    ax.text(
        0.0,
        1.02,
        text,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )


def figure_dataset_inventory(ppe: dict, person: dict) -> None:
    splits = ["train", "val", "test"]
    labels = ["Train", "Val", "Test"]
    x = np.arange(len(splits))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for ax, key, ylabel, fmt in (
        (axes[0], "images", "Images", "{:,.0f}"),
        (axes[1], "boxes", "Bounding boxes", "{:,.0f}"),
    ):
        ppe_values = [ppe[s][key] for s in splits]
        person_values = [person[s][key] for s in splits]
        bars1 = ax.bar(x - width / 2, ppe_values, width, color=TEAL, label="PPE dataset")
        bars2 = ax.bar(x + width / 2, person_values, width, color=BLUE, label="Person dataset")
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by split")
        style_ax(ax)
        bar_labels(ax, bars1, fmt)
        bar_labels(ax, bars2, fmt)
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    fig.suptitle("Dataset inventory", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "PPE: 15,500 images. Person: 13,017 images. Counts are read from the dataset folders and YOLO label files.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig01_dataset_inventory.png")


def figure_ppe_class_distribution(ppe: dict) -> None:
    splits = ["train", "val", "test"]
    labels = ["Train", "Val", "Test"]
    classes = [("helmet", TEAL), ("head", AMBER), ("vest", BLUE)]
    bottoms = np.zeros(len(splits))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for index, (name, color) in enumerate(classes):
        values = np.array([ppe[s]["by_class"].get(name, 0) for s in splits])
        ax.bar(labels, values, bottom=bottoms, color=color, label=name.title(), width=0.58)
        if index == 0:
            for i, value in enumerate(values):
                ax.text(i, value / 2, f"{value:,}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottoms += values
    for i, total in enumerate(bottoms):
        ax.text(i, total, f"{total:,.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylabel("Bounding boxes")
    ax.set_title("PPE annotations by class and split")
    style_ax(ax)
    ax.legend(ncol=3, loc="upper right")
    fig.text(
        0.02,
        0.01,
        "The PPE dataset is single-domain construction imagery. Class imbalance is visible: helmet boxes dominate; head and vest are less frequent.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig02_ppe_class_distribution.png")


def figure_person_source_split() -> None:
    manifest = ROOT / "datasets" / "construction_person_clean_v1" / "dataset_manifest.csv"
    counts: Counter[tuple[str, str]] = Counter()
    with manifest.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            counts[(row["original_dataset"], row["assigned_split"])] += 1
    sources = ["tu_dresden", "ultralytics_construction_ppe"]
    source_labels = ["TU Dresden", "Ultralytics Construction PPE"]
    splits = ["train", "val", "test"]
    colors = {"train": TEAL, "val": AMBER, "test": BLUE}
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(sources))
    bottoms = np.zeros(len(sources))
    for split in splits:
        values = np.array([counts[(source, split)] for source in sources])
        ax.bar(x, values, bottom=bottoms, color=colors[split], width=0.5, label=split.title())
        for i, value in enumerate(values):
            if value >= 250:
                ax.text(i, bottoms[i] + value / 2, f"{value:,}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottoms += values
    for i, total in enumerate(bottoms):
        ax.text(i, total, f"{int(round(total)):,}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, source_labels)
    ax.set_ylabel("Images")
    ax.set_title("Person dataset composition and grouped splits")
    style_ax(ax)
    ax.legend(ncol=3, loc="upper right")
    fig.text(
        0.02,
        0.01,
        "Splits are scene-grouped, not random image splits. The person dataset supports hard-subset and generalization checks; test_frozen is not used for tuning.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig03_person_source_split.png")


def figure_box_height_distributions(ppe: dict) -> None:
    ppe_colors = {"helmet": TEAL, "head": AMBER, "vest": BLUE}
    ppe_heights = collect_heights(
        [ROOT / "datasets" / "ppe" / "train" / "labels"],
        {0: "helmet", 1: "head", 2: "vest"},
    )
    person_heights = collect_heights(
        [ROOT / "datasets" / "construction_person_clean_v1" / "labels" / "val"],
        {0: "person"},
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    bins = np.linspace(0, 100, 36)
    for name, values in ppe_heights.items():
        axes[0].hist(values, bins=bins, density=True, alpha=0.45, color=ppe_colors[name], label=name.title())
        median = float(np.median(values)) if values else 0.0
        axes[0].axvline(median, color=ppe_colors[name], linewidth=1.2, linestyle="--")
    axes[0].set_xlabel("Box height (% of image height)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("PPE box heights (training split)")
    style_ax(axes[0])
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=MUTED, linewidth=1.2, linestyle="--", label="Median"))
    axes[0].legend(handles=handles, loc="upper right", ncol=2, fontsize=8)

    values = person_heights["person"]
    axes[1].hist(values, bins=bins, density=True, alpha=0.6, color=SLATE)
    median = float(np.median(values)) if values else 0.0
    axes[1].axvline(median, color=RED, linewidth=1.3, linestyle="--", label=f"Median {median:.1f}%")
    axes[1].set_xlabel("Box height (% of image height)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Person box heights (validation split)")
    style_ax(axes[1])
    axes[1].legend(loc="upper right", fontsize=8)
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    fig.suptitle("Object scale distributions", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "Normalised box height is used as a scale proxy. The val_hard person subset deliberately stresses smaller and truncated workers.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig06_box_height_distributions.png")


def figure_person_recall_conditions(summary: list[dict]) -> None:
    resolutions = [640, 960, 1280]
    colors = {640: BLUE, 960: TEAL, 1280: AMBER}
    height_keys = ["recall_height_lt32", "recall_height_32_96", "recall_height_ge96"]
    height_labels = ["<32 px", "32-96 px", ">=96 px"]
    area_keys = ["recall_small_area", "recall_medium_area", "recall_large_area"]
    area_labels = ["Small", "Medium", "Large"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    width = 0.24
    for panel, keys, labels, title in (
        (axes[0], height_keys, height_labels, "Recall by person height"),
        (axes[1], area_keys, area_labels, "Recall by box area"),
    ):
        x = np.arange(len(labels))
        for index, imgsz in enumerate(resolutions):
            row = find_result(summary, "baseline_yolov8n", imgsz)
            values = [float(row.get(key) or 0.0) * 100 for key in keys]
            bars = panel.bar(x + (index - 1) * width, values, width, color=colors[imgsz], label=f"{imgsz} px")
            for bar, value in zip(bars, values):
                panel.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
        panel.set_xticks(x, labels)
        panel.set_ylim(0, 100)
        panel.set_ylabel("Recall (%)")
        panel.set_title(title)
        style_ax(panel)
        panel.legend(ncol=3, loc="upper right", fontsize=8)
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    fig.suptitle("Person recall by height and area on val_hard", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "At conf=0.35. The small-area bucket contains only 5 GT boxes. The <32 px height bucket contains 1 GT box. Treat those buckets as diagnostic, not reliable estimates.",
        fontsize=7.3,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, "fig07_person_recall_by_condition.png")


def figure_model_selection(summary: list[dict]) -> None:
    resolutions = [640, 960, 1280]
    models = [("baseline_yolov8n", "Baseline YOLOv8n", TEAL), ("v2_corehardval", "V2 hard-val tuned", AMBER)]
    metrics = [("mAP50", "mAP@0.50"), ("mAP50-95", "mAP@0.50:0.95")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for panel, (key, title) in zip(axes, metrics):
        for model, label, color in models:
            values = [float(find_result(summary, model, imgsz)[key]) for imgsz in resolutions]
            panel.plot(resolutions, values, marker="o", linewidth=2.0, color=color, label=label)
            for x, value in zip(resolutions, values):
                panel.annotate(f"{value:.3f}", (x, value), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=color)
        panel.set_xticks(resolutions)
        panel.set_xlabel("Person inference resolution (px)")
        panel.set_ylabel("Score")
        panel.set_title(title)
        panel.set_ylim(0.25, 0.85)
        style_ax(panel)
        panel.legend(loc="lower left", fontsize=8)
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    fig.suptitle("Person detector model and resolution selection on val_hard", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "Baseline 960 is the selected production operating point: it improves mAP over 640 and avoids the latency cost of 1280. V2 does not beat the baseline.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "fig08_model_selection.png")


def figure_person_operating_point(summary: list[dict]) -> None:
    resolutions = [640, 960, 1280]
    width = 0.26
    x = np.arange(len(resolutions))
    precision = []
    recall = []
    for imgsz in resolutions:
        row = find_result(summary, "baseline_yolov8n", imgsz)
        precision.append(float(row["precision_conf035"]) * 100)
        recall.append(float(row["recall_conf035"]) * 100)
    precision = np.array(precision)
    recall = np.array(recall)
    f1 = 2 * precision * recall / (precision + recall)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    bars1 = ax.bar(x - width, precision, width, color=TEAL, label="Precision")
    bars2 = ax.bar(x, recall, width, color=BLUE, label="Recall")
    bars3 = ax.bar(x + width, f1, width, color=AMBER, label="F1")
    for bars in (bars1, bars2, bars3):
        bar_labels(ax, bars, "{:.1f}", offset=2)
    ax.set_xticks(x, [str(value) for value in resolutions])
    ax.set_xlabel("Person inference resolution (px)")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 100)
    ax.set_title("Operational person-detector operating point on val_hard")
    style_ax(ax)
    ax.legend(ncol=3, loc="upper right", fontsize=8)
    fig.text(
        0.02,
        0.01,
        "Box matching at IoU 0.5 and conf=0.35. F1 is computed from the displayed precision and recall values.",
        fontsize=7.5,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig09_person_operating_point.png")


def figure_latency_scaling() -> None:
    labels = [
        "Person 640",
        "Person 960",
        "Person 1280",
        "Person + PPE 640",
        "Person + PPE 960",
        "Tiled 640 pipeline",
        "Hybrid 640 pipeline",
    ]
    values = [2.90, 5.39, 9.81, 5.65, 10.34, 11.95, 24.86]
    colors = [TEAL, RED, TEAL, BLUE, PURPLE, MUTED, MUTED]
    order = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    colors = [colors[i] for i in order]
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    bars = ax.barh(labels, values, color=colors, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(value + 0.25, bar.get_y() + bar.get_height() / 2, f"{value:.2f} ms", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Median latency per image (ms)")
    ax.set_xlim(0, 28)
    ax.set_title("Detector-only latency scaling")
    style_ax(ax, grid_axis="x")
    fig.text(
        0.02,
        0.01,
        "Controlled diagnostic on 16 val_hard images, batch 8, RTX 4070 Laptop GPU at normal high-clock state. Tiled and hybrid rows are pipeline diagnostics, not production configurations.",
        fontsize=7.2,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig10_latency_scaling.png")


def figure_ppe_training_curves() -> None:
    path = ROOT / "runs" / "site_sentinel" / "yolov8n_ppe" / "results.csv"
    frame = pd.read_csv(path)
    frame.columns = [column.strip() for column in frame.columns]
    epochs = frame["epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.6))
    plots = [
        (axes[0, 0], ["train/box_loss", "val/box_loss"], ["Train", "Validation"], "Box loss"),
        (axes[0, 1], ["train/cls_loss", "val/cls_loss"], ["Train", "Validation"], "Class loss"),
        (axes[1, 0], ["metrics/precision(B)", "metrics/recall(B)"], ["Precision", "Recall"], "Detection metrics"),
        (axes[1, 1], ["metrics/mAP50(B)", "metrics/mAP50-95(B)"], ["mAP@0.50", "mAP@0.50:0.95"], "Mean average precision"),
    ]
    colors = [TEAL, AMBER]
    for ax, keys, labels, title in plots:
        for key, label, color in zip(keys, labels, colors):
            ax.plot(epochs, frame[key], marker="o", markersize=3.5, linewidth=1.8, color=color, label=label)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        style_ax(ax)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Loss")
    axes[0, 1].set_ylabel("Loss")
    axes[1, 0].set_ylabel("Score")
    axes[1, 1].set_ylabel("Score")
    add_panel_label(axes[0, 0], "(a)")
    add_panel_label(axes[0, 1], "(b)")
    add_panel_label(axes[1, 0], "(c)")
    add_panel_label(axes[1, 1], "(d)")
    fig.suptitle("PPE detector training history (10 epochs)", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "The run resumed from last.pt with AdamW, batch 8, imgsz 640, seed 42. Validation curves are for checkpoint monitoring, not a held-out test claim.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig11_ppe_training_curves.png")


def copy_existing_figures() -> None:
    copies = [
        (ROOT / "runs" / "site_sentinel" / "yolov8n_ppe" / "BoxPR_curve.png", "fig12_ppe_pr_curve.png"),
        (ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "confusion_matrix_conf025.png", "fig13_ppe_confusion_matrix.png"),
        (ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "confusion_matrix_conf025_normalized.png", "fig13b_ppe_confusion_matrix_normalized.png"),
    ]
    for source, name in copies:
        if source.is_file():
            shutil.copy2(source, OUT / name)
            print(f"copied {name}")


def figure_ppe_error_breakdown() -> None:
    path = ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "error_counts_by_class.csv"
    frame = pd.read_csv(path)
    classes = frame["class"].tolist()
    x = np.arange(len(classes))
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    gt_parts = [
        ("tp", "True positive", TEAL),
        ("missed", "Missed", RED),
        ("misclassified_out", "Misclassified", AMBER),
    ]
    bottoms = np.zeros(len(classes))
    for key, label, color in gt_parts:
        values = frame[key].to_numpy()
        axes[0].bar(x, values, bottom=bottoms, color=color, width=0.55, label=label)
        bottoms += values
    for i, total in enumerate(bottoms):
        axes[0].text(i, total, f"{total:,.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, [name.title() for name in classes])
    axes[0].set_ylabel("Ground-truth boxes")
    axes[0].set_title("GT outcomes at conf=0.25")
    style_ax(axes[0])
    axes[0].legend(loc="upper right", fontsize=8)

    fp_parts = [
        ("duplicate_fp", "Duplicate", PURPLE),
        ("other_fp", "Other background", MUTED),
        ("pred_misclassified_in", "Class confusion", AMBER),
    ]
    bottoms = np.zeros(len(classes))
    for key, label, color in fp_parts:
        values = frame[key].to_numpy()
        axes[1].bar(x, values, bottom=bottoms, color=color, width=0.55, label=label)
        bottoms += values
    for i, total in enumerate(bottoms):
        axes[1].text(i, total, f"{total:,.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, [name.title() for name in classes])
    axes[1].set_ylabel("False-positive predictions")
    axes[1].set_title("FP decomposition at conf=0.25")
    style_ax(axes[1])
    axes[1].legend(loc="upper right", fontsize=8)
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    fig.suptitle("PPE detector error decomposition on the original pre-dedup test split", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "Pre-dedup diagnostic only: 9,708 TP, 1,113 missed, 41 misclassified out, 1,724 FP total "
        "(1,683 background, including 233 duplicate; 41 class-confusion). Headline clean test metrics "
        "are in fig31. Counts are box-level, not image-level.",
        fontsize=7.5,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "fig14_ppe_error_breakdown.png")


def figure_ppe_recall_conditions() -> None:
    area = pd.read_csv(ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "area_bucket_metrics.csv")
    crowded = pd.read_csv(ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "crowded_metrics.csv")
    overlap = pd.read_csv(ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "overlap_metrics.csv")
    classes = ["helmet", "head", "vest"]
    colors = {"helmet": TEAL, "head": AMBER, "vest": BLUE}

    def split_bucket(frame: pd.DataFrame, column: str) -> tuple[list[str], dict[str, list[float]], dict[str, list[int]]]:
        buckets = ["small", "medium", "large"]
        values = {name: [] for name in classes}
        support = {name: [] for name in classes}
        for name in classes:
            for bucket in buckets:
                row = frame[(frame["class_bucket"] == f"{name}:{bucket}")]
                values[name].append(float(row["recall"].iloc[0]) * 100 if not row.empty else 0.0)
                support[name].append(int(row["gt"].iloc[0]) if not row.empty else 0)
        return buckets, values, support

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    width = 0.24
    buckets, values, support = split_bucket(area, "area")
    x = np.arange(len(buckets))
    for index, name in enumerate(classes):
        bars = axes[0].bar(x + (index - 1) * width, values[name], width, color=colors[name], label=name.title())
        for bar, value in zip(bars, values[name]):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}", ha="center", va="bottom", fontsize=6.8)
    axes[0].set_xticks(x, [bucket.title() for bucket in buckets])
    axes[0].set_ylabel("Recall (%)")
    axes[0].set_ylim(0, 118)
    axes[0].set_title("Recall by box area")
    style_ax(axes[0])
    axes[0].legend(ncol=3, loc="upper right", fontsize=7.5)

    x = np.arange(len(classes))
    sparse = [float(crowded[crowded["class_crowded"] == f"{name}:sparse"]["recall"].iloc[0]) * 100 for name in classes]
    dense = [float(crowded[crowded["class_crowded"] == f"{name}:crowded"]["recall"].iloc[0]) * 100 for name in classes]
    axes[1].bar(x - width / 2, sparse, width, color=TEAL, label="Sparse")
    axes[1].bar(x + width / 2, dense, width, color=RED, label="Crowded")
    for i, (left, right) in enumerate(zip(sparse, dense)):
        axes[1].text(i - width / 2, left + 1.5, f"{left:.0f}", ha="center", va="bottom", fontsize=6.8)
        axes[1].text(i + width / 2, right + 1.5, f"{right:.0f}", ha="center", va="bottom", fontsize=6.8)
    axes[1].set_xticks(x, [name.title() for name in classes])
    axes[1].set_ylim(0, 118)
    axes[1].set_title("Recall by scene crowding")
    style_ax(axes[1])
    axes[1].legend(loc="upper right", fontsize=7.5)

    isolated = [float(overlap[overlap["class_overlap"] == f"{name}:isolated"]["recall"].iloc[0]) * 100 for name in classes]
    overlapped = [float(overlap[overlap["class_overlap"] == f"{name}:overlapped"]["recall"].iloc[0]) * 100 for name in classes]
    axes[2].bar(x - width / 2, isolated, width, color=TEAL, label="Isolated")
    axes[2].bar(x + width / 2, overlapped, width, color=RED, label="Overlapped")
    for i, (left, right) in enumerate(zip(isolated, overlapped)):
        axes[2].text(i - width / 2, left + 1.5, f"{left:.0f}", ha="center", va="bottom", fontsize=6.8)
        axes[2].text(i + width / 2, right + 1.5, f"{right:.0f}", ha="center", va="bottom", fontsize=6.8)
    axes[2].set_xticks(x, [name.title() for name in classes])
    axes[2].set_ylim(0, 118)
    axes[2].set_title("Recall by overlap")
    style_ax(axes[2])
    axes[2].legend(loc="upper right", fontsize=7.5)

    for panel, label in zip(axes, ["(a)", "(b)", "(c)"]):
        add_panel_label(panel, label)
    fig.suptitle("PPE recall under scale, crowding, and overlap (test split)", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "Small-object and overlapped buckets have low support, especially head:overlapped (4 GT) and vest:overlapped (45 GT). Use these patterns as diagnostics.",
        fontsize=7.3,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "fig15_ppe_recall_conditions.png")


def figure_ppe_error_examples() -> None:
    base = ROOT / "outputs" / "phase7_evaluation" / "error_analysis" / "examples"
    cases = [
        ("Missed helmet", "ds1_hard_hat_workers4166_missed_helmet.jpg"),
        ("Missed head", "ds1_hard_hat_workers360_missed_head.jpg"),
        ("Missed vest", "ds2_helmet_jacket_00039_missed_vest.jpg"),
        ("False helmet", "ds2_helmet_jacket_10442_false_helmet.jpg"),
        ("False head", "ds2_helmet_jacket_05543_false_head.jpg"),
        ("False vest", "ds2_helmet_jacket_04556_false_vest.jpg"),
        ("Duplicate", "ds1_hard_hat_workers3684_duplicate.jpg"),
        ("Occlusion / overlap", "ds2_helmet_jacket_08804_occlusion_overlap.jpg"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.0))
    for ax, (title, filename) in zip(axes.ravel(), cases):
        path = base / filename
        if path.is_file():
            ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Representative PPE error cases from the test split", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "These are selected diagnostic examples, not a random sample. They illustrate failure modes; they are not evidence of a population error rate.",
        fontsize=7.5,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig16_ppe_error_examples.png", dpi=180)


def figure_recovery_tracking() -> None:
    path = ROOT / "outputs" / "phase12_person_recovery" / "aggregate.csv"
    frame = pd.read_csv(path)
    order = [
        ("baseline", "Baseline"),
        ("person960", "Person 960"),
        ("tile640", "Tile 640"),
        ("tile640_guard", "Tile 640 guarded"),
        ("hybrid640_tile640", "Hybrid 640"),
        ("hybrid640_tile640_untracked", "Hybrid untracked"),
    ]
    frame = frame.set_index("experiment").loc[[name for name, _ in order]].reset_index()
    labels = [label for _, label in order]
    x = np.arange(len(labels))
    colors = [TEAL, RED, MUTED, MUTED, PURPLE, MUTED]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.6))
    panels = [
        ("processing_fps", "Processing FPS", "{:.2f}"),
        ("id_switch_events", "ID-switch events", "{:.0f}"),
        ("person_detections", "Person detections", "{:,.0f}"),
        ("recovered_candidates", "Recovered candidates", "{:,.0f}"),
    ]
    for ax, (key, title, fmt) in zip(axes.ravel(), panels):
        values = frame[key].to_numpy()
        bars = ax.bar(x, values, color=colors, width=0.64)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, fmt.format(value), ha="center", va="bottom", fontsize=7.4)
        ax.set_xticks(x, labels, rotation=18, ha="right")
        ax.set_title(title)
        style_ax(ax)
    add_panel_label(axes[0, 0], "(a)")
    add_panel_label(axes[0, 1], "(b)")
    add_panel_label(axes[1, 0], "(c)")
    add_panel_label(axes[1, 1], "(d)")
    fig.suptitle("Person-recovery and tracking trade-offs on five independent videos", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "8,609 processed frames. Operational counts without human ground truth. Hybrid recovers more candidate people but costs throughput and increases ID switches; it is not the production choice.",
        fontsize=7.3,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig17_recovery_tracking_tradeoffs.png")


def figure_stage_timings() -> None:
    path = ROOT / "outputs" / "phase7_evaluation" / "performance" / "video_stage_summary.csv"
    frame = pd.read_csv(path)
    stages = [
        ("mean_detect_ms", "Detection", RED),
        ("mean_read_ms", "Decode / read", MUTED),
        ("mean_associate_ms", "Association", BLUE),
        ("mean_write_ms", "Encode / write", SLATE),
        ("mean_visualize_ms", "Visualisation", PURPLE),
        ("mean_temporal_ms", "Temporal update", AMBER),
        ("mean_violation_ms", "Violation gate", TEAL),
    ]
    labels = ["Multiple workers", "Occlusion", "Single worker"]
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    left = np.zeros(len(frame))
    y = np.arange(len(frame))
    for key, label, color in stages:
        values = frame[key].to_numpy()
        ax.barh(y, values, left=left, color=color, height=0.55, label=label)
        left += values
    for i, total in enumerate(left):
        ax.text(total + 0.4, i, f"{total:.1f} ms", va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean frame time (ms)")
    ax.set_title("Pipeline stage timing on simulated video inputs")
    style_ax(ax, grid_axis="x")
    ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5)
    fig.text(
        0.02,
        0.01,
        "Phase 6 simulated clips (448-480 px), not the production workload. Detection dominates frame time; these timings are not an end-to-end FPS claim.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig18_stage_timings.png")


def add_box(ax, x, y, w, h, title, subtitle="", face="#ffffff", edge=TEAL, title_color=INK, subtitle_color=MUTED) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        linewidth=1.5,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.60, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_color)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.1, color=subtitle_color)


def arrow(ax, start, end, color=MUTED, rad=0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.5,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
        )
    )


def figure_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 5.4))
    ax.set_xlim(0, 185)
    ax.set_ylim(0, 55)
    ax.axis("off")
    add_box(ax, 2, 22, 18, 10, "Video input", "upload or local clip", edge=SLATE)
    add_box(ax, 26, 22, 18, 10, "Frame decode", "skip/resize", edge=SLATE)
    add_box(ax, 50, 38, 24, 10, "Person detector", "YOLOv8n | 960 | conf 0.35", edge=TEAL)
    add_box(ax, 50, 6, 24, 10, "PPE detector", "YOLOv8n-PPE | 640 | conf 0.25", edge=AMBER)
    add_box(ax, 80, 38, 20, 10, "ByteTrack", "person IDs", edge=TEAL)
    add_box(ax, 106, 22, 24, 10, "Association", "spatial score >= 0.58", edge=BLUE)
    add_box(ax, 136, 22, 20, 10, "Violation gate", "helmet + vest evidence", edge=RED)
    add_box(ax, 162, 22, 22, 10, "Temporal evidence", "15-frame window | min 3", edge=PURPLE)
    add_box(ax, 162, 6, 22, 10, "Outputs", "alerts | CSV/JSON | annotated MP4", edge=SLATE)

    arrow(ax, (20, 27), (26, 27))
    arrow(ax, (44, 30), (50, 42), rad=-0.1)
    arrow(ax, (44, 24), (50, 11), rad=0.1)
    arrow(ax, (74, 43), (80, 43))
    arrow(ax, (100, 43), (110, 32), rad=-0.05)
    arrow(ax, (74, 11), (110, 24), rad=-0.08)
    arrow(ax, (130, 27), (136, 27))
    arrow(ax, (156, 27), (162, 27))
    arrow(ax, (173, 22), (173, 16))
    ax.text(92, 51.5, "Tracked person branch", fontsize=8.4, color=TEAL, ha="center", fontweight="bold")
    ax.text(92, 2.0, "PPE branch", fontsize=8.4, color=AMBER, ha="center", fontweight="bold")
    fig.suptitle("SiteSentinel inference pipeline", fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "Both detectors run on each decoded frame. Person boxes receive ByteTrack IDs; PPE detections remain untracked and are associated to people before evidence gating.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "fig19_pipeline_diagram.png", dpi=200)


def figure_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 55)
    ax.axis("off")
    add_box(ax, 3, 31, 28, 13, "React dashboard", "Vite build served locally", edge=BLUE)
    add_box(ax, 48, 31, 30, 13, "Starlette API", "uploads | status | video | CSV", edge=TEAL)
    add_box(ax, 94, 31, 28, 13, "JobManager", "single background worker", edge=AMBER)
    add_box(ax, 94, 8, 28, 13, "CombinedDetector", "person + PPE models", edge=RED)
    add_box(ax, 48, 8, 30, 13, "Run store", "outputs/dashboard/runs", edge=SLATE)
    add_box(ax, 3, 8, 28, 13, "Browser playback", "annotated H.264 video", edge=BLUE)
    arrow(ax, (31, 39), (48, 39), rad=0.0, color=BLUE)
    arrow(ax, (48, 36), (31, 36), rad=0.0, color=MUTED)
    arrow(ax, (78, 39), (94, 39), rad=0.0, color=AMBER)
    arrow(ax, (108, 31), (108, 21), rad=0.0, color=RED)
    arrow(ax, (94, 14), (78, 14), rad=0.0, color=SLATE)
    arrow(ax, (63, 21), (63, 31), rad=0.0, color=TEAL)
    arrow(ax, (48, 12), (31, 12), rad=0.0, color=MUTED)
    ax.text(39.5, 43.0, "HTTP", fontsize=7.8, color=MUTED, ha="center")
    ax.text(86, 43.0, "enqueue", fontsize=7.8, color=MUTED, ha="center")
    ax.text(111, 26.0, "process", fontsize=7.8, color=MUTED, ha="left")
    ax.text(86, 16.5, "write artefacts", fontsize=7.8, color=MUTED, ha="center")
    ax.text(66, 27.0, "serve results", fontsize=7.8, color=MUTED, ha="left")
    fig.suptitle("Local dashboard architecture", fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "The system is a local demonstration stack, not a deployed multi-user service. Processing is serialised through one worker and results are served from local run artefacts.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "fig20_system_architecture.png", dpi=200)


def figure_evaluation_protocol() -> None:
    audit = json.loads(
        (ROOT / "outputs" / "final_ppe_dedup" / "dedup_audit.json").read_text(encoding="utf-8")
    )
    fig, ax = plt.subplots(figsize=(13.0, 5.4))
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 55)
    ax.axis("off")

    add_box(
        ax,
        3,
        38,
        34,
        10,
        "PPE strict dedup train/val",
        f"{audit['removed_from_eval']:,} eval copies removed; clean val {audit['kept_counts']['val']:,}",
        edge=TEAL,
    )
    add_box(ax, 47, 38, 32, 10, "Clean val selection", "mAP50-95 first; fixed F1 tie-break", edge=AMBER)
    add_box(
        ax,
        89,
        38,
        34,
        10,
        "Strict clean PPE test",
        f"{audit['kept_counts']['test']:,} images; scored once",
        edge=GREEN,
    )
    add_box(ax, 132, 38, 26, 10, "Legacy PPE test", "2,751; diagnostic only", edge=MUTED)

    add_box(ax, 3, 21, 34, 10, "Person train / val", "grouped scenes; val_hard stress subset", edge=BLUE)
    add_box(ax, 47, 21, 32, 10, "Model selection", "baseline vs V2 | 640/960/1280", edge=AMBER)
    add_box(ax, 89, 21, 34, 10, "Selected configuration", "YOLOv8n @ 960 | conf 0.35", edge=GREEN)
    add_box(ax, 132, 21, 26, 10, "Independent videos", "5 clips | operational evidence", edge=PURPLE)

    add_box(ax, 3, 4, 34, 9, "Person test_frozen", "locked; never used for tuning", edge=RED)
    add_box(ax, 47, 4, 32, 9, "Rejected alternatives", "tiled | hybrid | tracking variants", edge=MUTED)

    arrow(ax, (37, 43), (47, 43), color=TEAL)
    arrow(ax, (79, 43), (89, 43), color=TEAL)
    arrow(ax, (37, 26), (47, 26), color=BLUE)
    arrow(ax, (79, 26), (89, 26), color=AMBER)
    arrow(ax, (123, 26), (132, 26), color=PURPLE)

    ax.text(80, 51.0, "evaluate once on the held-out split", fontsize=7.6, color=TEAL, ha="center")
    ax.text(80, 34.0, "select on validation evidence only", fontsize=7.6, color=AMBER, ha="center")
    ax.text(127, 34.0, "operational evidence", fontsize=7.4, color=PURPLE, ha="center")
    ax.text(20, 17.0, "not used for model selection", fontsize=7.2, color=RED, ha="center")
    ax.text(63, 17.0, "not selected for production", fontsize=7.2, color=MUTED, ha="center")

    fig.suptitle("Evaluation and selection protocol", fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        "PPE architecture choice uses strict clean validation only after both checkpoints were retrained on the clean train split; the clean test was scored once. The original 2,751-image PPE test is diagnostic. Person model choice uses val_hard only; test_frozen is not used for tuning. Independent videos provide operational evidence without human ground truth.",
        fontsize=7.3,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "fig21_evaluation_protocol.png", dpi=200)


def figure_video_inventory() -> None:
    path = ROOT / "outputs" / "phase12_person_recovery" / "summary.csv"
    frame = pd.read_csv(path)
    frame = frame[frame["experiment"] == "baseline"].copy()
    frame = frame.drop_duplicates("video")
    frame = frame.reset_index(drop=True)
    labels = [f"Video {i + 1}" for i in range(len(frame))]
    durations = frame["duration_seconds"].to_numpy()
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    bars = ax.bar(labels, durations, color=[TEAL, BLUE, AMBER, PURPLE, SLATE], width=0.6)
    for bar, (_, row) in zip(bars, frame.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{row['duration_seconds']:.1f}s | {int(row['width'])}x{int(row['height'])} | {row['fps']:.1f} fps",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )
    ax.set_ylabel("Duration (seconds)")
    ax.set_title("Independent evaluation videos")
    ax.set_ylim(0, max(durations) * 1.22)
    style_ax(ax)
    fig.text(
        0.02,
        0.01,
        "Five independent clips, 8,609 processed frames. They differ in viewpoint, resolution, lighting, and crowd density; no human ground truth is available.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig22_video_inventory.png")


def copy_dashboard_and_qualitative() -> None:
    screenshot = Path(r"C:\Users\vlctus\AppData\Local\Temp\opencode\glass_dashboard_v4.png")
    if screenshot.is_file():
        shutil.copy2(screenshot, OUT / "fig23_dashboard_ui.png")
        print("copied fig23_dashboard_ui.png")
    base = ROOT / "outputs" / "phase12_person_recovery" / "VISUAL_COMPARISONS"
    cases = [
        ("dashboard_frame332", "fig24_qual_dashboard_frame332.jpg"),
        ("vid1_frame1103", "fig25_qual_vid1_frame1103.jpg"),
        ("vid2_frame197", "fig26_qual_vid2_frame197.jpg"),
        ("vid3_frame152", "fig27_qual_vid3_frame152.jpg"),
        ("vid3_frame426", "fig28_qual_vid3_frame426.jpg"),
        ("vid4_frame453", "fig29_qual_vid4_frame453.jpg"),
    ]
    for stem, name in cases:
        source = base / f"{stem}_comparison.jpg"
        if source.is_file():
            shutil.copy2(source, OUT / name)
            print(f"copied {name}")


def figure_ppe_dedup_audit() -> None:
    base = ROOT / "outputs" / "final_ppe_dedup"
    audit = json.loads((base / "dedup_audit.json").read_text(encoding="utf-8"))
    selection = json.loads((base / "selection.json").read_text(encoding="utf-8"))
    test = json.loads((base / "test_results.json").read_text(encoding="utf-8"))
    val = pd.read_csv(base / "validation_results.csv")
    fixed = val[val["protocol"] == "fixed_conf0.25_iou0.50"].copy()
    standard = val[val["protocol"] == "standard_conf0.001"].copy()
    selected_fixed = next(row for row in test["rows"] if row["protocol"] == "fixed_conf0.25_iou0.50")
    selected_standard = next(row for row in test["rows"] if row["protocol"] == "standard_conf0.001")

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5))
    split_labels = ["val", "test"]
    before = [audit["source_counts"][split] for split in split_labels]
    after = [audit["kept_counts"][split] for split in split_labels]
    x = np.arange(len(split_labels))
    width = 0.36
    bars_before = axes[0].bar(x - width / 2, before, width, label="original", color=MUTED)
    bars_after = axes[0].bar(x + width / 2, after, width, label="deduplicated", color=TEAL)
    bar_labels(axes[0], bars_before)
    bar_labels(axes[0], bars_after)
    axes[0].set_xticks(x, [label.upper() for label in split_labels])
    axes[0].set_ylabel("images")
    axes[0].set_title("Evaluation images after dedup")
    axes[0].legend(loc="upper right", fontsize=8)
    style_ax(axes[0])

    audit_names = ["Exact groups", "Near groups", "Removed eval images", "Advisory near pairs"]
    audit_values = [
        audit["exact_group_count"],
        audit["near_group_count"],
        audit["removed_from_eval"],
        audit["near_duplicate_pair_count"],
    ]
    bars = axes[1].barh(range(4), audit_values, color=[TEAL, BLUE, RED, AMBER])
    for index, bar in enumerate(bars):
        axes[1].text(
            bar.get_width() + max(audit_values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{audit_values[index]:,}",
            va="center",
            fontsize=7.5,
            color=INK,
        )
    axes[1].set_yticks(range(4), audit_names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(audit_values) * 1.18)
    axes[1].set_xlabel("count")
    axes[1].set_title("Duplicate audit")
    style_ax(axes[1], grid_axis="x")

    models = fixed["model"].tolist()
    short_names = ["v8n", "v11n"]
    f1_values = fixed["f1"].to_numpy(dtype=float)
    map_by_model = standard.set_index("model")["mAP50_95"]
    map_values = np.asarray([map_by_model[model] for model in models], dtype=float)
    x = np.arange(len(models))
    bars_f1 = axes[2].bar(
        x - width / 2,
        f1_values,
        width,
        label="fixed F1",
        color=[GREEN if model == selection["selected"] else MUTED for model in models],
    )
    bars_map = axes[2].bar(
        x + width / 2,
        map_values,
        width,
        label="standard mAP50-95",
        color=[TEAL if model == selection["selected"] else BLUE for model in models],
    )
    bar_labels(axes[2], bars_f1, fmt="{:.3f}")
    bar_labels(axes[2], bars_map, fmt="{:.3f}")
    axes[2].set_xticks(x, short_names)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("Clean validation selection")
    axes[2].legend(loc="upper right", fontsize=8)
    style_ax(axes[2])

    fig.suptitle("PPE strict audit and clean retrained selection", fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(
        0.02,
        0.01,
        f"Selected {selection['selected']}: clean test fixed F1 {selected_fixed['f1']:.4f}, "
        f"standard mAP50-95 {selected_standard['mAP50_95']:.4f}. Both checkpoints were retrained "
        f"on the clean train split; residual cross-split near pairs: {audit['near_duplicate_pair_count']}.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    save(fig, "fig30_ppe_dedup_audit.png")


def figure_ppe_clean_vs_legacy() -> None:
    base = ROOT / "outputs" / "final_ppe_dedup"
    clean = json.loads((base / "test_results.json").read_text(encoding="utf-8"))
    audit = json.loads((base / "dedup_audit.json").read_text(encoding="utf-8"))
    fixed = next(row for row in clean["rows"] if row["protocol"] == "fixed_conf0.25_iou0.50")
    standard = next(row for row in clean["rows"] if row["protocol"] == "standard_conf0.001")
    history_path = ROOT / "outputs" / "phase8_5_robustness" / "second_ppe" / "comparison" / "comparison.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    legacy = {row["metric"]: float(row["baseline"]) for row in history["deltas"]}
    rows = [
        ("Precision", legacy["Operational precision"], fixed["precision"]),
        ("Recall", legacy["Operational recall"], fixed["recall"]),
        ("F1", legacy["Operational F1"], fixed["f1"]),
        ("mAP50-95", legacy["Standard mAP50-95"], standard["mAP50_95"]),
    ]
    labels = [row[0] for row in rows]
    legacy_values = np.asarray([row[1] for row in rows], dtype=float)
    clean_values = np.asarray([row[2] for row in rows], dtype=float)
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    bars_legacy = ax.bar(x - width / 2, legacy_values, width, label="original test (2,751)", color=MUTED)
    bars_clean = ax.bar(
        x + width / 2,
        clean_values,
        width,
        label=f"strict clean retrained test ({audit['kept_counts']['test']:,})",
        color=TEAL,
    )
    bar_labels(ax, bars_legacy, fmt="{:.3f}")
    bar_labels(ax, bars_clean, fmt="{:.3f}")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("metric value")
    ax.set_title(f"{clean['selected']} PPE headline metrics: legacy vs strict clean retrained test")
    ax.legend(loc="upper right", fontsize=8)
    style_ax(ax)
    fig.text(
        0.02,
        0.01,
        "Legacy = original frozen test used in the early architecture comparison; strict clean = "
        "both checkpoints retrained on deduplicated train, selected on clean val, and test scored once. "
        "Residual cross-split near pairs at dHash ≤5 are zero.",
        fontsize=7.4,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, "fig31_ppe_clean_vs_legacy.png")


def main() -> None:
    ppe = ppe_stats()
    person = person_stats()
    summary = json.loads((ROOT / "outputs" / "final_person_evaluation" / "results.json").read_text(encoding="utf-8"))["rows"]

    figure_dataset_inventory(ppe, person)
    figure_ppe_class_distribution(ppe)
    figure_person_source_split()

    ppe_pairs = choose_pairs(
        ROOT / "datasets" / "ppe" / "train" / "images",
        ROOT / "datasets" / "ppe" / "train" / "labels",
        min_boxes=2,
        n=9,
    )
    annotated_grid(
        ppe_pairs,
        {0: "helmet", 1: "head", 2: "vest"},
        {0: TEAL, 1: AMBER, 2: BLUE},
        "PPE annotation examples (training split)",
        "fig04_ppe_samples.png",
    )

    person_pairs = choose_pairs(
        ROOT / "datasets" / "construction_person_clean_v1" / "images" / "val",
        ROOT / "datasets" / "construction_person_clean_v1" / "labels" / "val",
        min_boxes=1,
        n=9,
    )
    annotated_grid(
        person_pairs,
        {0: "person"},
        {0: TEAL},
        "Person annotation examples (validation split)",
        "fig05_person_samples.png",
    )

    figure_box_height_distributions(ppe)
    figure_person_recall_conditions(summary)
    figure_model_selection(summary)
    figure_person_operating_point(summary)
    figure_latency_scaling()
    figure_ppe_training_curves()
    copy_existing_figures()
    figure_ppe_error_breakdown()
    figure_ppe_dedup_audit()
    figure_ppe_clean_vs_legacy()
    figure_ppe_recall_conditions()
    figure_ppe_error_examples()
    figure_recovery_tracking()
    figure_stage_timings()
    figure_pipeline_diagram()
    figure_system_architecture()
    figure_evaluation_protocol()
    figure_video_inventory()
    copy_dashboard_and_qualitative()

    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
