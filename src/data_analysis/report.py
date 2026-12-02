"""Markdown report generation for the Phase 1 dataset analysis."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from .analyze import DatasetAnalysis, SMALL_AREA_PX, MEDIUM_AREA_PX, _bbox_stats


def _fmt(value) -> str:
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a"
        if abs(value) >= 1000:
            return f"{value:,.1f}"
        return f"{value:.3f}"
    return str(value)


def _image_dim_summary(split) -> tuple:
    width = split.image_widths[split.image_widths > 0]
    height = split.image_heights[split.image_heights > 0]
    if not width.size:
        return None
    pairs = np.stack([split.image_widths, split.image_heights], axis=1)
    pairs = pairs[(pairs[:, 0] > 0) & (pairs[:, 1] > 0)]
    unique = np.unique(pairs, axis=0)
    values, counts = np.unique(pairs, axis=0, return_counts=True)
    common = values[int(np.argmax(counts))]
    return {
        "min_w": int(width.min()), "max_w": int(width.max()),
        "min_h": int(height.min()), "max_h": int(height.max()),
        "unique": int(unique.shape[0]),
        "common": f"{int(common[0])}x{int(common[1])}",
        "common_count": int(counts.max()),
        "mean_w": float(width.mean()), "mean_h": float(height.mean()),
    }


def _table(headers: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def report_section(analysis: DatasetAnalysis, chart_prefix: str = "charts") -> str:
    summary = analysis.summary()
    names = analysis.class_names
    splits = list(analysis.splits.keys())
    totals = summary["totals"]
    out: List[str] = []

    out.append(f"## Dataset: `{analysis.spec.name}`\n")
    out.append(f"- Physical root: `{analysis.spec.root}`")
    out.append(f"- YAML: `{analysis.spec.yaml_path}`")
    out.append(f"- Classes ({len(names)}): " + ", ".join(f"`{i} = {n}`" for i, n in enumerate(names)))
    for note in analysis.spec.notes:
        out.append(f"- Note: {note}")
    out.append("")

    out.append("### Verification summary\n")
    out.append(_table(
        ["Split", "Images", "Label files", "Matched labels", "Objects",
         "Missing labels", "Orphan labels", "Unreadable images", "Empty labels"],
        [[s, _fmt(v["images"]), _fmt(v["label_files"]), _fmt(v["matched_label_files"]),
          _fmt(v["objects"]), _fmt(v["missing_label_images"]), _fmt(v["orphan_labels"]),
          _fmt(v["unreadable_images"]), _fmt(v["empty_label_files"])]
         for s, v in summary["splits"].items()],
    ))
    out.append("")

    out.append("### Class distribution\n")
    rows = []
    overall_counts = analysis.overall_class_counts()
    for cid, name in enumerate(names):
        per_split = [analysis.splits[s].class_counts[cid] for s in splits]
        rows.append([
            f"`{cid}` {name}",
            *[_fmt(v) for v in per_split],
            _fmt(overall_counts[cid]),
            f"{totals['class_percentages'][cid]:.2f}%",
        ])
    rows.append([
        "**Total**",
        *[_fmt(analysis.splits[s].object_count) for s in splits],
        _fmt(totals["objects"]),
        "100%",
    ])
    out.append(_table(["Class", *splits, "All splits", "Share"], rows))
    out.append("")
    if totals["imbalance_ratio_max_over_min"]:
        out.append(
            f"Class imbalance ratio (largest / smallest class): "
            f"**{totals['imbalance_ratio_max_over_min']:.2f} : 1**."
        )
        out.append("")

    out.append("![Class distribution](charts/01_class_distribution.png)\n")
    out.append("![Overall class share](charts/02_overall_class_share.png)\n")
    out.append("![Images containing each class](charts/10_images_containing_class.png)\n")

    out.append("### Bounding-box geometry and object size\n")
    rows = []
    for split in splits:
        for cid, name in enumerate(names):
            stats = _bbox_stats(analysis.splits[split].bbox_arrays[cid])
            rows.append([
                split, f"`{cid}` {name}", _fmt(stats["count"]),
                _fmt(stats["mean_w_norm"]), _fmt(stats["mean_h_norm"]),
                _fmt(stats["median_w_px"]), _fmt(stats["median_h_px"]),
                _fmt(stats["median_area_px"]),
            ])
    out.append(_table(
        ["Split", "Class", "Count", "Mean w (norm)", "Mean h (norm)",
         "Median w (px)", "Median h (px)", "Median area (px²)"],
        rows,
    ))
    out.append("")
    out.append(
        f"Ultralytics/COCO-style size definitions are used below: "
        f"small = area < {SMALL_AREA_PX:,} px² (32×32), "
        f"medium = area < {MEDIUM_AREA_PX:,} px² (96×96), "
        f"large = area ≥ {MEDIUM_AREA_PX:,} px². Pixel areas depend on source "
        f"resolution and should be interpreted alongside normalized sizes."
    )
    out.append("")
    rows = []
    for cid, name in enumerate(names):
        totals_bucket = {"small": 0, "medium": 0, "large": 0}
        for split in analysis.splits.values():
            for bucket in totals_bucket:
                totals_bucket[bucket] += split.size_bucket_counts.get(cid, {}).get(bucket, 0)
        total = sum(totals_bucket.values())
        share = (lambda v: f"{v / total * 100:.1f}%" if total else "n/a")
        rows.append([f"`{cid}` {name}", _fmt(total),
                     _fmt(totals_bucket["small"]), share(totals_bucket["small"]),
                     _fmt(totals_bucket["medium"]), share(totals_bucket["medium"]),
                     _fmt(totals_bucket["large"]), share(totals_bucket["large"])])
    out.append(_table(
        ["Class", "Instances", "Small", "Small %", "Medium", "Medium %", "Large", "Large %"],
        rows,
    ))
    out.append("")
    out.append("![Bounding-box dimensions](charts/04_bbox_dimensions.png)\n")
    out.append("![Bounding-box area](charts/05_bbox_area_boxplot.png)\n")
    out.append("![Object size buckets](charts/06_object_size_buckets.png)\n")
    out.append("![Bounding-box centers](charts/09_bbox_center_heatmap.png)\n")

    out.append("### Annotation quality\n")
    rows = []
    for split, value in summary["splits"].items():
        q = value["data_quality"]
        rows.append([
            split, _fmt(q["invalid_lines"]), _fmt(q["invalid_class_ids"]),
            _fmt(q["invalid_boxes"]), _fmt(q["out_of_bounds"]),
            _fmt(q["duplicate_lines"]), _fmt(q["conflicting_boxes"]),
        ])
    out.append(_table(
        ["Split", "Invalid lines", "Invalid class IDs", "Invalid boxes",
         "Out of bounds", "Duplicate lines", "Conflicting boxes"],
        rows,
    ))
    out.append("")
    total_issues = analysis.total_issue_count()
    out.append(f"Total recorded annotation issues: **{total_issues:,}**.")
    out.append("")
    out.append("![Class co-occurrence](charts/08_class_cooccurrence.png)\n")

    out.append("### Objects per image and image dimensions\n")
    rows = []
    for split, value in summary["splits"].items():
        dims = _image_dim_summary(analysis.splits[split])
        rows.append([
            split,
            _fmt(value["mean_objects_per_image"]),
            _fmt(value["median_objects_per_image"]),
            _fmt(value["max_objects_per_image"]),
            f"{dims['min_w']}–{dims['max_w']}" if dims else "n/a",
            f"{dims['min_h']}–{dims['max_h']}" if dims else "n/a",
            dims["unique"] if dims else "n/a",
            f"{dims['common']} ({dims['common_count']})" if dims else "n/a",
        ])
    out.append(_table(
        ["Split", "Mean objects/img", "Median objects/img", "Max objects/img",
         "Width range", "Height range", "Unique sizes", "Most common size"],
        rows,
    ))
    out.append("")
    out.append("![Objects per image](charts/03_objects_per_image.png)\n")
    out.append("![Image dimensions](charts/07_image_dimensions.png)\n")

    roles = summary["scene_indices"]
    has_head = roles["head"] is not None
    has_nohelmet = roles["nohelmet"] is not None
    has_novest = roles["novest"] is not None
    has_person = any(
        name.lower() in ("person", "worker", "workers", "people") for name in names
    )

    out.append("### Violation-relevant scene statistics\n")
    out.append(
        "These counts describe label-level scenes only. No dataset used here contains a "
        "worker/person class, so they are not worker-level violation counts."
    )
    out.append("")
    head_header = (
        "Images with head but no helmet" if has_head
        else ("Images with NoHelmet but no Helmet" if has_nohelmet else "Head signal")
    )
    vest_header = (
        "Images with explicit NoVest" if has_novest
        else "Images with objects but no vest"
    )
    rows = []
    for split, value in summary["splits"].items():
        scenes = value["potential_scenes"]
        rows.append([
            split, _fmt(scenes["head_without_helmet"]),
            _fmt(scenes["any_object_without_helmet"]),
            _fmt(scenes["any_object_without_vest"]),
        ])
    out.append(_table(
        ["Split", head_header, "Images with objects but no helmet", vest_header],
        rows,
    ))
    out.append("")

    out.append("### Interpretation and limitations for this dataset\n")
    if has_head:
        out.append(
            "- The `head` class represents uncovered heads; it is the closest available "
            "signal for a potential missing-helmet case. A helmet box at the same head "
            "location indicates helmet presence."
        )
    if has_nohelmet:
        out.append(
            "- This dataset contains an explicit `NoHelmet` class, so the uncovered-head "
            "state is directly annotated rather than only implied by a `head` class."
        )
    if has_novest:
        out.append(
            "- This dataset contains an explicit `NoVest` class. Missing-vest status can "
            "therefore be learned directly in a future supervised experiment, unlike the "
            "primary PPE dataset where it must be inferred from vest absence."
        )
    else:
        out.append(
            "- There is **no explicit `NoVest` class**. Missing-vest status must be inferred "
            "at worker level from the absence of a detected `vest` box, which is a rule-based "
            "inference and not a directly trained classifier."
        )
    if not has_person:
        out.append(
            "- There is **no worker/person class** in this dataset. Worker detection will be "
            "provided separately by a pretrained COCO person detector in Phase 3."
        )
    if totals["imbalance_ratio_max_over_min"]:
        counts = analysis.overall_class_counts()
        largest = names[int(np.argmax(counts))]
        positive = [int(c) if c > 0 else np.inf for c in counts]
        smallest = names[int(np.argmin(positive))]
        out.append(
            f"- The dominant class is `{largest}` ({totals['class_percentages'][int(np.argmax(counts))]:.2f}% "
            f"of objects); the rarest class is `{smallest}`. This imbalance is likely to "
            f"affect per-class recall and must be checked in Phase 5."
        )
    out_of_bounds = sum(
        value["data_quality"]["out_of_bounds"] for value in summary["splits"].values()
    )
    if out_of_bounds:
        out.append(
            f"- {out_of_bounds:,} box(es) extend slightly beyond the normalized image "
            "boundary. They were retained because training pipelines clip such boxes, but "
            "they should be reviewed before any future training on this dataset."
        )
    if "test" not in analysis.splits:
        out.append(
            "- This dataset has **no test split**; only train/validation are available. "
            "Any future experiment must create a held-out split before unbiased evaluation."
        )
    else:
        out.append(
            "- The test split is reported here only for data auditing. It has not been used "
            "for training, model selection, or hyperparameter tuning, and must remain untouched "
            "until Phase 5 evaluation."
        )
    if analysis.spec.name == "jhboyo":
        out.append(
            "- This is a different source with a different class schema and image domain. "
            "It is documented as a possible future experiment and was **not merged** with "
            "the primary PPE dataset."
        )
    out.append("")

    out.append("### Figures\n")
    for name in [
        "01_class_distribution.png", "02_overall_class_share.png",
        "03_objects_per_image.png", "04_bbox_dimensions.png",
        "05_bbox_area_boxplot.png", "06_object_size_buckets.png",
        "07_image_dimensions.png", "08_class_cooccurrence.png",
        "09_bbox_center_heatmap.png", "10_images_containing_class.png",
    ]:
        out.append(f"- `{chart_prefix}/{name}`")
    out.append("")

    return "\n".join(out)


def write_report(analysis: DatasetAnalysis, report_path: Path,
                 chart_prefix: str = "charts") -> Path:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    title = f"# Phase 1 Dataset Analysis — `{analysis.spec.name}`\n"
    body = report_section(analysis, chart_prefix)
    report_path.write_text(title + "\n" + body, encoding="utf-8")
    return report_path
