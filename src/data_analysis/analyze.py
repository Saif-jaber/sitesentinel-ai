"""Core dataset analysis engine.

Reads a DatasetSpec, validates every annotation, and produces per-split
statistics plus derived arrays used by the chart/report layer.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import csv
import json
import math

import numpy as np
from PIL import Image

from .dataset import (
    DatasetSpec,
    SplitPaths,
    label_path_for,
    list_images,
    parse_label_file,
)

SMALL_AREA_PX = 32 * 32
MEDIUM_AREA_PX = 96 * 96
SIZE_BUCKETS = ("small", "medium", "large")
DEFAULT_MAX_ISSUES = 20000


@dataclass
class SplitAnalysis:
    name: str
    images_dir: Path
    labels_dir: Path
    image_count: int = 0
    label_file_count: int = 0
    matched_label_count: int = 0
    object_count: int = 0
    empty_label_files: int = 0
    missing_label_images: List[str] = field(default_factory=list)
    orphan_labels: List[str] = field(default_factory=list)
    unreadable_images: List[Tuple[str, str]] = field(default_factory=list)

    class_counts: np.ndarray = None
    class_image_counts: np.ndarray = None
    per_image_objects: np.ndarray = None
    per_image_class_counts: np.ndarray = None
    image_widths: np.ndarray = None
    image_heights: np.ndarray = None
    cooccurrence: np.ndarray = None

    bbox_arrays: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)
    size_bucket_counts: Dict[int, Dict[str, int]] = field(default_factory=dict)

    invalid_lines: int = 0
    invalid_class_ids: int = 0
    invalid_boxes: int = 0
    out_of_bounds: int = 0
    duplicate_lines: int = 0
    conflicting_boxes: int = 0

    issue_type_counts: Counter = field(default_factory=Counter)
    issues: List[dict] = field(default_factory=list)
    issues_truncated: int = 0

    potential_head_no_helmet: int = 0
    potential_any_no_helmet: int = 0
    potential_any_no_vest: int = 0

    _image_rows: List[list] = field(default_factory=list)

    def add_issues(self, issues: List[dict], cap: int) -> None:
        for issue in issues:
            self.issue_type_counts[issue["type"]] += 1
            if len(self.issues) < cap:
                self.issues.append(issue)
            else:
                self.issues_truncated += 1


@dataclass
class DatasetAnalysis:
    spec: DatasetSpec
    splits: Dict[str, SplitAnalysis] = field(default_factory=dict)
    max_issues: int = DEFAULT_MAX_ISSUES

    @property
    def class_names(self) -> List[str]:
        return self.spec.class_names

    @property
    def num_classes(self) -> int:
        return len(self.spec.class_names)

    def total_images(self) -> int:
        return sum(s.image_count for s in self.splits.values())

    def total_objects(self) -> int:
        return sum(s.object_count for s in self.splits.values())

    def overall_class_counts(self) -> np.ndarray:
        total = np.zeros(self.num_classes, dtype=np.int64)
        for split in self.splits.values():
            total += split.class_counts
        return total

    def overall_class_image_counts(self) -> np.ndarray:
        total = np.zeros(self.num_classes, dtype=np.int64)
        for split in self.splits.values():
            total += split.class_image_counts
        return total

    def overall_cooccurrence(self) -> np.ndarray:
        total = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        for split in self.splits.values():
            total += split.cooccurrence
        return total

    def overall_per_image_objects(self) -> np.ndarray:
        arrays = [s.per_image_objects for s in self.splits.values() if s.per_image_objects is not None]
        return np.concatenate(arrays) if arrays else np.array([], dtype=np.int64)

    def overall_bbox(self, class_id: int, key: str) -> np.ndarray:
        arrays = [
            s.bbox_arrays[class_id][key]
            for s in self.splits.values()
            if s.bbox_arrays and class_id in s.bbox_arrays
        ]
        arrays = [a for a in arrays if a.size]
        return np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)

    def total_issue_count(self) -> int:
        return sum(sum(s.issue_type_counts.values()) for s in self.splits.values())

    def summary(self) -> dict:
        counts = self.overall_class_counts()
        total_objects = int(counts.sum())
        percentages = (
            (counts / total_objects * 100.0).tolist() if total_objects else [0.0] * self.num_classes
        )
        nonzero = [int(c) for c in counts if c > 0]
        imbalance_ratio = (max(nonzero) / min(nonzero)) if nonzero else None

        split_summary = {}
        for name, split in self.splits.items():
            split_summary[name] = {
                "images": split.image_count,
                "label_files": split.label_file_count,
                "matched_label_files": split.matched_label_count,
                "objects": split.object_count,
                "empty_label_files": split.empty_label_files,
                "missing_label_images": len(split.missing_label_images),
                "orphan_labels": len(split.orphan_labels),
                "unreadable_images": len(split.unreadable_images),
                "class_counts": split.class_counts.tolist(),
                "class_image_counts": split.class_image_counts.tolist(),
                "mean_objects_per_image": (
                    float(np.mean(split.per_image_objects)) if split.per_image_objects.size else 0.0
                ),
                "median_objects_per_image": (
                    float(np.median(split.per_image_objects)) if split.per_image_objects.size else 0.0
                ),
                "max_objects_per_image": (
                    int(split.per_image_objects.max()) if split.per_image_objects.size else 0
                ),
                "object_size_buckets": {
                    self.class_names[cid]: split.size_bucket_counts.get(cid, {})
                    for cid in range(self.num_classes)
                },
                "data_quality": {
                    "invalid_lines": split.invalid_lines,
                    "invalid_class_ids": split.invalid_class_ids,
                    "invalid_boxes": split.invalid_boxes,
                    "out_of_bounds": split.out_of_bounds,
                    "duplicate_lines": split.duplicate_lines,
                    "conflicting_boxes": split.conflicting_boxes,
                },
                "potential_scenes": {
                    "head_without_helmet": split.potential_head_no_helmet,
                    "any_object_without_helmet": split.potential_any_no_helmet,
                    "any_object_without_vest": split.potential_any_no_vest,
                },
            }

        return {
            "dataset": self.spec.name,
            "root": str(self.spec.root),
            "yaml": str(self.spec.yaml_path) if self.spec.yaml_path else None,
            "class_names": self.class_names,
            "scene_indices": scene_indices(self.class_names),
            "notes": self.spec.notes,
            "totals": {
                "images": self.total_images(),
                "objects": self.total_objects(),
                "class_counts": counts.tolist(),
                "class_percentages": [round(p, 3) for p in percentages],
                "imbalance_ratio_max_over_min": round(imbalance_ratio, 3) if imbalance_ratio else None,
                "issues": self.total_issue_count(),
            },
            "splits": split_summary,
        }

    def export_csv(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "split_summary.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "split", "images", "label_files", "matched_labels", "objects",
                "empty_label_files", "missing_label_images", "orphan_labels",
                "unreadable_images", "invalid_lines", "invalid_class_ids",
                "invalid_boxes", "out_of_bounds", "duplicate_lines",
                "conflicting_boxes", "mean_objects_per_image", "median_objects_per_image",
                "max_objects_per_image",
            ])
            for name, s in self.splits.items():
                writer.writerow([
                    name, s.image_count, s.label_file_count, s.matched_label_count,
                    s.object_count, s.empty_label_files, len(s.missing_label_images),
                    len(s.orphan_labels), len(s.unreadable_images), s.invalid_lines,
                    s.invalid_class_ids, s.invalid_boxes, s.out_of_bounds,
                    s.duplicate_lines, s.conflicting_boxes,
                    round(float(np.mean(s.per_image_objects)), 4) if s.per_image_objects.size else 0,
                    round(float(np.median(s.per_image_objects)), 4) if s.per_image_objects.size else 0,
                    int(s.per_image_objects.max()) if s.per_image_objects.size else 0,
                ])

        with open(out_dir / "class_counts.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "split", "class_id", "class_name", "instances",
                "percent_of_split_objects", "images_containing_class",
            ])
            for name, s in self.splits.items():
                total = s.object_count if s.object_count else 1
                for cid, cname in enumerate(self.class_names):
                    writer.writerow([
                        name, cid, cname, int(s.class_counts[cid]),
                        round(float(s.class_counts[cid]) / total * 100.0, 4),
                        int(s.class_image_counts[cid]),
                    ])

        with open(out_dir / "bbox_stats.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "split", "class_id", "class_name", "instances",
                "mean_width_norm", "mean_height_norm", "mean_area_norm",
                "median_width_px", "median_height_px", "median_area_px",
                "mean_area_px", "pct_small", "pct_medium", "pct_large",
            ])
            for name, s in self.splits.items():
                for cid, cname in enumerate(self.class_names):
                    stats = _bbox_stats(s.bbox_arrays.get(cid, {}))
                    bucket = s.size_bucket_counts.get(cid, {})
                    btotal = sum(bucket.values()) or 1
                    writer.writerow([
                        name, cid, cname, int(stats["count"]),
                        round(stats["mean_w_norm"], 6), round(stats["mean_h_norm"], 6),
                        round(stats["mean_area_norm"], 6),
                        round(stats["median_w_px"], 2), round(stats["median_h_px"], 2),
                        round(stats["median_area_px"], 2), round(stats["mean_area_px"], 2),
                        round(bucket.get("small", 0) / btotal * 100.0, 3),
                        round(bucket.get("medium", 0) / btotal * 100.0, 3),
                        round(bucket.get("large", 0) / btotal * 100.0, 3),
                    ])

        with open(out_dir / "object_size_buckets.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "class_id", "class_name", "small", "medium", "large", "total"])
            for name, s in self.splits.items():
                for cid, cname in enumerate(self.class_names):
                    bucket = s.size_bucket_counts.get(cid, {})
                    writer.writerow([
                        name, cid, cname,
                        bucket.get("small", 0), bucket.get("medium", 0), bucket.get("large", 0),
                        sum(bucket.values()),
                    ])

        with open(out_dir / "image_stats.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            header = ["split", "image", "width", "height", "objects"] + [
                f"count_{c}" for c in self.class_names
            ]
            writer.writerow(header)
            for name, s in self.splits.items():
                for row in s._image_rows:
                    writer.writerow([name] + list(row))

        with open(out_dir / "class_cooccurrence.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["class"] + self.class_names)
            for name, split in self.splits.items():
                matrix = split.cooccurrence
                writer.writerow([f"--- {name} ---"] + [""] * self.num_classes)
                for cid, cname in enumerate(self.class_names):
                    writer.writerow([cname] + [int(v) for v in matrix[cid]])
            overall = self.overall_cooccurrence()
            writer.writerow(["--- overall ---"] + [""] * self.num_classes)
            for cid, cname in enumerate(self.class_names):
                writer.writerow([cname] + [int(v) for v in overall[cid]])

        with open(out_dir / "data_quality_issues.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "file", "line", "type", "detail"])
            for name, s in self.splits.items():
                for issue in s.issues:
                    writer.writerow([
                        issue.get("split", name), issue.get("file", ""),
                        issue.get("line", ""), issue.get("type", ""),
                        issue.get("detail", ""),
                    ])

        with open(out_dir / "missing_labels.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "image"])
            for name, s in self.splits.items():
                for image in s.missing_label_images:
                    writer.writerow([name, image])

        with open(out_dir / "orphan_labels.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "label"])
            for name, s in self.splits.items():
                for label in s.orphan_labels:
                    writer.writerow([name, label])

        with open(out_dir / "unreadable_images.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "image", "error"])
            for name, s in self.splits.items():
                for image, error in s.unreadable_images:
                    writer.writerow([name, image, error])

    def export_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.summary(), handle, indent=2)


def _image_row(split: SplitAnalysis, index: int, image_key: str, counts: np.ndarray) -> list:
    return [
        image_key,
        int(split.image_widths[index]),
        int(split.image_heights[index]),
        int(split.per_image_objects[index]),
        *[int(c) for c in counts],
    ]


def scene_indices(class_names: List[str]) -> dict:
    """Resolve class roles from names so scene counters work for both datasets."""
    lower = [name.lower().strip() for name in class_names]

    def find(predicate) -> Optional[int]:
        return next((i for i, name in enumerate(lower) if predicate(name)), None)

    return {
        "helmet": find(lambda n: n == "helmet" or n == "hardhat" or n == "hard_hat"),
        "head": find(lambda n: n == "head"),
        "vest": find(lambda n: n == "vest" or n == "safety_vest"),
        "novest": find(lambda n: "novest" in n or "no_vest" in n),
        "nohelmet": find(lambda n: "nohelmet" in n or "no_helmet" in n),
    }


def _read_image_size(path: Path) -> Tuple[int, int, Optional[str]]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                return 0, 0, "non-positive image dimensions"
            return int(width), int(height), None
    except Exception as exc:
        return 0, 0, str(exc)


def _bbox_stats(arrays: Dict[str, np.ndarray]) -> dict:
    def safe_median(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.median(finite)) if finite.size else 0.0

    def safe_mean(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.mean(finite)) if finite.size else 0.0

    w_norm = arrays.get("w_norm", np.array([], dtype=np.float64))
    h_norm = arrays.get("h_norm", np.array([], dtype=np.float64))
    area_norm = arrays.get("area_norm", np.array([], dtype=np.float64))
    w_px = arrays.get("w_px", np.array([], dtype=np.float64))
    h_px = arrays.get("h_px", np.array([], dtype=np.float64))
    area_px = arrays.get("area_px", np.array([], dtype=np.float64))
    return {
        "count": int(w_norm.size),
        "mean_w_norm": safe_mean(w_norm),
        "mean_h_norm": safe_mean(h_norm),
        "mean_area_norm": safe_mean(area_norm),
        "median_w_px": safe_median(w_px),
        "median_h_px": safe_median(h_px),
        "median_area_px": safe_median(area_px),
        "mean_area_px": safe_mean(area_px),
    }


def _analyze_split(
    split: SplitPaths,
    class_names: List[str],
    max_issues: int,
    progress: Optional[Callable[[str, int, int], None]] = None,
    max_images: Optional[int] = None,
) -> SplitAnalysis:
    num_classes = len(class_names)
    all_images = list_images(split.images_dir)
    images = all_images[:max_images] if max_images else all_images
    label_files = sorted(split.labels_dir.rglob("*.txt")) if split.labels_dir.is_dir() else []

    result = SplitAnalysis(
        name=split.name,
        images_dir=split.images_dir,
        labels_dir=split.labels_dir,
        image_count=len(images),
        label_file_count=len(label_files),
    )
    result.class_counts = np.zeros(num_classes, dtype=np.int64)
    result.class_image_counts = np.zeros(num_classes, dtype=np.int64)
    result.cooccurrence = np.zeros((num_classes, num_classes), dtype=np.int64)
    result.per_image_objects = np.zeros(len(images), dtype=np.int64)
    result.per_image_class_counts = np.zeros((len(images), num_classes), dtype=np.int64)
    result.image_widths = np.zeros(len(images), dtype=np.int64)
    result.image_heights = np.zeros(len(images), dtype=np.int64)
    result.bbox_arrays = {
        cid: {
            "xc": [], "yc": [], "w_norm": [], "h_norm": [], "area_norm": [],
            "w_px": [], "h_px": [], "area_px": [],
        }
        for cid in range(num_classes)
    }
    result.size_bucket_counts = {
        cid: {bucket: 0 for bucket in SIZE_BUCKETS} for cid in range(num_classes)
    }
    result._image_rows = []
    roles = scene_indices(class_names)
    helmet_idx = roles["helmet"]
    head_idx = roles["head"]
    vest_idx = roles["vest"]
    novest_idx = roles["novest"]
    nohelmet_idx = roles["nohelmet"]

    with ThreadPoolExecutor(max_workers=16) as executor:
        sizes = list(executor.map(_read_image_size, [p for p in images]))

    matched_labels = set()

    for index, image_path in enumerate(images):
        image_key = image_path.relative_to(split.images_dir).as_posix()
        width, height, read_error = sizes[index]
        result.image_widths[index] = width
        result.image_heights[index] = height
        if read_error:
            result.unreadable_images.append((image_key, read_error))

        label_path = label_path_for(image_path, split.images_dir, split.labels_dir)
        if not label_path.exists():
            result.missing_label_images.append(image_key)
        else:
            matched_labels.add(label_path)
            parsed = parse_label_file(
                label_path, num_classes, split.name, image_key
            )
            result.invalid_lines += parsed.invalid_lines
            result.invalid_class_ids += parsed.invalid_class_ids
            result.invalid_boxes += parsed.invalid_boxes
            result.out_of_bounds += parsed.out_of_bounds
            result.duplicate_lines += parsed.duplicate_lines
            result.conflicting_boxes += parsed.conflicting_boxes
            result.add_issues(parsed.issues, max_issues)

            if not parsed.records:
                result.empty_label_files += 1

            present = set()
            for record in parsed.records:
                cid = record.class_id
                result.class_counts[cid] += 1
                result.object_count += 1
                result.per_image_objects[index] += 1
                result.per_image_class_counts[index, cid] += 1
                present.add(cid)

                w_px = record.w * width if width > 0 else math.nan
                h_px = record.h * height if height > 0 else math.nan
                area_norm = record.w * record.h
                area_px = w_px * h_px if width > 0 else math.nan

                arrays = result.bbox_arrays[cid]
                arrays["xc"].append(record.xc)
                arrays["yc"].append(record.yc)
                arrays["w_norm"].append(record.w)
                arrays["h_norm"].append(record.h)
                arrays["area_norm"].append(area_norm)
                arrays["w_px"].append(w_px)
                arrays["h_px"].append(h_px)
                arrays["area_px"].append(area_px)

                if math.isfinite(area_px):
                    if area_px < SMALL_AREA_PX:
                        result.size_bucket_counts[cid]["small"] += 1
                    elif area_px < MEDIUM_AREA_PX:
                        result.size_bucket_counts[cid]["medium"] += 1
                    else:
                        result.size_bucket_counts[cid]["large"] += 1

            for cid in present:
                result.class_image_counts[cid] += 1
                for other in present:
                    result.cooccurrence[cid, other] += 1

            counts = result.per_image_class_counts[index]
            has_helmet = (counts[helmet_idx] > 0) if helmet_idx is not None else False
            head_signal = None
            if head_idx is not None:
                head_signal = counts[head_idx] > 0
            elif nohelmet_idx is not None:
                head_signal = counts[nohelmet_idx] > 0
            if head_signal and not has_helmet:
                result.potential_head_no_helmet += 1
            if result.per_image_objects[index] > 0 and not has_helmet:
                result.potential_any_no_helmet += 1
            if novest_idx is not None:
                if counts[novest_idx] > 0:
                    result.potential_any_no_vest += 1
            elif result.per_image_objects[index] > 0:
                has_vest = (counts[vest_idx] > 0) if vest_idx is not None else False
                if not has_vest:
                    result.potential_any_no_vest += 1

        result._image_rows.append(
            _image_row(result, index, image_key, result.per_image_class_counts[index])
        )

        if progress and (index + 1) % 500 == 0:
            progress(split.name, index + 1, len(images))

    result.matched_label_count = len(matched_labels)
    image_stems = {
        path.relative_to(split.images_dir).with_suffix("").as_posix()
        for path in all_images
    }
    result.orphan_labels = sorted(
        path.relative_to(split.labels_dir).as_posix()
        for path in label_files
        if path.relative_to(split.labels_dir).with_suffix("").as_posix()
        not in image_stems
    )

    for cid in range(num_classes):
        result.bbox_arrays[cid] = {
            key: np.asarray(values, dtype=np.float64)
            for key, values in result.bbox_arrays[cid].items()
        }

    return result


def analyze_dataset(
    spec: DatasetSpec,
    max_issues: int = DEFAULT_MAX_ISSUES,
    progress: Optional[Callable[[str, int, int], None]] = None,
    max_images: Optional[int] = None,
) -> DatasetAnalysis:
    analysis = DatasetAnalysis(spec=spec, max_issues=max_issues)
    for split_name, split_paths in spec.splits.items():
        if progress:
            progress(split_name, 0, 0)
        analysis.splits[split_name] = _analyze_split(
            split_paths, spec.class_names, max_issues, progress, max_images
        )
    return analysis
