"""Chart generation for the Phase 1 dataset analysis.

All figures are produced from real dataset contents only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .analyze import DatasetAnalysis, SMALL_AREA_PX, MEDIUM_AREA_PX

PALETTE = [
    "#f59e0b",
    "#ef4444",
    "#22c55e",
    "#8b5cf6",
    "#0ea5e9",
    "#eab308",
    "#ec4899",
    "#14b8a6",
]

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#111c33",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "axes.titlecolor": "#f8fafc",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#e2e8f0",
    "grid.color": "#1e293b",
    "legend.facecolor": "#0f172a",
    "legend.edgecolor": "#334155",
    "font.size": 10,
})


def _class_colors(class_names: List[str]) -> Dict[str, str]:
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(class_names)}


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _class_distribution(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    splits = list(analysis.splits.keys())
    counts = np.array([analysis.splits[s].class_counts for s in splits], dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    pct = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(names))
    width = 0.8 / max(len(splits), 1)
    for i, split in enumerate(splits):
        axes[0].bar(x + (i - (len(splits) - 1) / 2) * width, counts[i], width,
                    label=split, color=PALETTE[i % len(PALETTE)])
    axes[0].set_xticks(x, names)
    axes[0].set_ylabel("Instances")
    axes[0].set_title("Class instances per split")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.4)

    for i, split in enumerate(splits):
        axes[1].bar(x + (i - (len(splits) - 1) / 2) * width, pct[i], width,
                    label=split, color=PALETTE[i % len(PALETTE)])
    axes[1].set_xticks(x, names)
    axes[1].set_ylabel("Share of split objects (%)")
    axes[1].set_title("Class share within each split")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.4)

    fig.suptitle(f"{analysis.spec.name.upper()} dataset — class distribution", fontsize=14)
    return _save(fig, out_dir, "01_class_distribution.png")


def _overall_share(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    counts = analysis.overall_class_counts()
    total = int(counts.sum())
    pct = counts / total * 100 if total else np.zeros_like(counts, dtype=float)
    colors = [_class_colors(names)[n] for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(names))
    bars = ax.barh(y, counts, color=colors)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Instances")
    ax.set_title(f"Overall class distribution ({total:,} objects)")
    for bar, value, share in zip(bars, counts, pct):
        ax.text(bar.get_width() + total * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{int(value):,}  ({share:.1f}%)", va="center", fontsize=10)
    ax.set_xlim(0, counts.max() * 1.25 if counts.size and counts.max() else 1)
    ax.grid(axis="x", alpha=0.4)
    return _save(fig, out_dir, "02_overall_class_share.png")


def _objects_per_image(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    splits = list(analysis.splits.keys())
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.4), squeeze=False)
    for ax, split in zip(axes[0], splits):
        data = analysis.splits[split].per_image_objects
        upper = int(min(max(np.percentile(data, 99) if data.size else 1, 1), 40))
        ax.hist(data, bins=np.arange(0, upper + 2) - 0.5, color=PALETTE[splits.index(split)],
                alpha=0.85, edgecolor="#0f172a")
        ax.set_title(f"{split}: objects per image")
        ax.set_xlabel("Objects")
        ax.set_ylabel("Images")
        ax.set_xlim(-0.5, upper + 0.5)
        ax.grid(axis="y", alpha=0.35)
        mean = float(np.mean(data)) if data.size else 0
        median = float(np.median(data)) if data.size else 0
        ax.axvline(mean, color="#f8fafc", linestyle="--", linewidth=1.2, label=f"mean {mean:.2f}")
        ax.axvline(median, color="#94a3b8", linestyle=":", linewidth=1.2, label=f"median {median:.0f}")
        ax.legend(fontsize=8)
    fig.suptitle(f"{analysis.spec.name.upper()} — objects per image", fontsize=14)
    fig.tight_layout()
    return _save(fig, out_dir, "03_objects_per_image.png")


def _bbox_size_scatter(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    fig, axes = plt.subplots(1, len(names), figsize=(5.0 * len(names), 4.4), squeeze=False)
    for cid, (ax, name) in enumerate(zip(axes[0], names)):
        w = analysis.overall_bbox(cid, "w_norm")
        h = analysis.overall_bbox(cid, "h_norm")
        if w.size > 8000:
            idx = np.linspace(0, w.size - 1, 8000).astype(int)
            w, h = w[idx], h[idx]
        if w.size:
            ax.hexbin(w, h, gridsize=45, extent=(0, 1, 0, 1), mincnt=1,
                      cmap="magma", bins="log")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Normalized width")
        ax.set_ylabel("Normalized height")
        ax.set_title(f"{name} (n={int(analysis.overall_class_counts()[cid]):,})")
    fig.suptitle(f"{analysis.spec.name.upper()} — normalized bounding-box dimensions", fontsize=14)
    fig.tight_layout()
    return _save(fig, out_dir, "04_bbox_dimensions.png")


def _bbox_area_boxplot(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    data = []
    labels = []
    for cid, name in enumerate(names):
        area = analysis.overall_bbox(cid, "area_px")
        area = area[np.isfinite(area) & (area > 0)]
        if area.size:
            data.append(area)
            labels.append(f"{name}\nn={area.size:,}")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if data:
        box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False,
                         medianprops={"color": "#f8fafc"})
        for patch, name in zip(box["boxes"], names):
            patch.set_facecolor(_class_colors(names)[name])
            patch.set_alpha(0.8)
        ax.set_yscale("log")
    ax.set_ylabel("Bounding-box area (pixels², log)")
    ax.set_title(f"{analysis.spec.name.upper()} — object pixel area by class")
    ax.grid(axis="y", alpha=0.35)
    return _save(fig, out_dir, "05_bbox_area_boxplot.png")


def _size_buckets(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    buckets = ("small", "medium", "large")
    bucket_colors = {"small": "#ef4444", "medium": "#f59e0b", "large": "#22c55e"}
    totals = {n: {b: 0 for b in buckets} for n in names}
    for split in analysis.splits.values():
        for cid, name in enumerate(names):
            for bucket in buckets:
                totals[name][bucket] += split.size_bucket_counts.get(cid, {}).get(bucket, 0)

    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for bucket in buckets:
        values = np.array([totals[n][bucket] for n in names], dtype=float)
        grand = np.array([sum(totals[n].values()) for n in names], dtype=float)
        shares = np.divide(values, grand, out=np.zeros_like(values), where=grand > 0) * 100
        ax.barh(y, shares, left=left, color=bucket_colors[bucket], label=bucket)
        left += shares
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of instances (%)")
    ax.set_title(
        f"{analysis.spec.name.upper()} — object size buckets "
        f"(small < {SMALL_AREA_PX}px², medium < {MEDIUM_AREA_PX}px², large ≥ {MEDIUM_AREA_PX}px²)"
    )
    ax.legend(title="COCO-style size", ncol=3, loc="lower right")
    ax.grid(axis="x", alpha=0.35)
    return _save(fig, out_dir, "06_object_size_buckets.png")


def _image_dimensions(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (split, split_data) in enumerate(analysis.splits.items()):
        width = split_data.image_widths
        height = split_data.image_heights
        valid = (width > 0) & (height > 0)
        ax.scatter(width[valid], height[valid], s=6, alpha=0.35,
                   color=PALETTE[i % len(PALETTE)], label=split)
    ax.set_xlabel("Image width (px)")
    ax.set_ylabel("Image height (px)")
    ax.set_title(f"{analysis.spec.name.upper()} — image dimensions")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, out_dir, "07_image_dimensions.png")


def _cooccurrence(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    matrix = analysis.overall_cooccurrence().astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for i in range(len(names)):
        for j in range(len(names)):
            value = int(matrix[i, j])
            color = "#0f172a" if matrix[i, j] > threshold else "#e2e8f0"
            ax.text(j, i, f"{value:,}", ha="center", va="center", color=color, fontsize=9)
    ax.set_title("Class co-occurrence (number of images)\ndiagonal = images containing the class")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, out_dir, "08_class_cooccurrence.png")


def _center_heatmaps(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows), squeeze=False)
    axes = axes.ravel()
    for cid, name in enumerate(names):
        ax = axes[cid]
        xc = analysis.overall_bbox(cid, "xc")
        yc = analysis.overall_bbox(cid, "yc")
        if xc.size:
            hist = ax.hist2d(xc, yc, bins=32, range=[[0, 1], [0, 1]], cmap="inferno")
            fig.colorbar(hist[3], ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_title(name)
        ax.set_xlabel("normalized x")
        ax.set_ylabel("normalized y")
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle(f"{analysis.spec.name.upper()} — bounding-box center distribution", fontsize=14)
    fig.tight_layout()
    return _save(fig, out_dir, "09_bbox_center_heatmap.png")


def _class_images(analysis: DatasetAnalysis, out_dir: Path) -> Path:
    names = analysis.class_names
    splits = list(analysis.splits.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    width = 0.8 / max(len(splits), 1)
    for i, split in enumerate(splits):
        counts = analysis.splits[split].class_image_counts
        ax.bar(x + (i - (len(splits) - 1) / 2) * width, counts, width,
               label=split, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x, names)
    ax.set_ylabel("Images containing class")
    ax.set_title(f"{analysis.spec.name.upper()} — image-level class presence")
    ax.legend()
    ax.grid(axis="y", alpha=0.35)
    return _save(fig, out_dir, "10_images_containing_class.png")


def generate_charts(analysis: DatasetAnalysis, out_dir: Path) -> List[Path]:
    out_dir = Path(out_dir)
    charts = [
        _class_distribution(analysis, out_dir),
        _overall_share(analysis, out_dir),
        _objects_per_image(analysis, out_dir),
        _bbox_size_scatter(analysis, out_dir),
        _bbox_area_boxplot(analysis, out_dir),
        _size_buckets(analysis, out_dir),
        _image_dimensions(analysis, out_dir),
        _cooccurrence(analysis, out_dir),
        _center_heatmaps(analysis, out_dir),
        _class_images(analysis, out_dir),
    ]
    return charts
