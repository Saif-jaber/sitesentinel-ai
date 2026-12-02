"""Dataset discovery and YOLO label parsing utilities.

This module never modifies dataset files. It only reads them and returns
structured metadata used by the analysis/reporting code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math

import yaml

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".pjpeg",
}

SPLIT_ALIASES = ("train", "val", "valid", "test")


@dataclass(frozen=True)
class SplitPaths:
    name: str
    images_dir: Path
    labels_dir: Path


@dataclass
class DatasetSpec:
    name: str
    root: Path
    splits: Dict[str, SplitPaths]
    class_names: List[str]
    yaml_path: Optional[Path] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class LabelRecord:
    class_id: int
    xc: float
    yc: float
    w: float
    h: float
    line_no: int


@dataclass
class LabelParseResult:
    records: List[LabelRecord] = field(default_factory=list)
    invalid_lines: int = 0
    invalid_class_ids: int = 0
    invalid_boxes: int = 0
    out_of_bounds: int = 0
    duplicate_lines: int = 0
    conflicting_boxes: int = 0
    issues: List[dict] = field(default_factory=list)


def _read_yaml(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return yaml.safe_load(handle) or {}
    except Exception:
        return {}


def _parse_names(raw) -> List[str]:
    if isinstance(raw, dict):
        keys = sorted(raw.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
        return [str(raw[k]) for k in keys]
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    return []


def find_jhboyo_root(base: Path) -> Optional[Path]:
    """Locate the directory that actually contains the train/valid split."""
    candidates = []
    for yaml_path in base.rglob("data.yaml"):
        root = yaml_path.parent
        has_split = any(
            (root / alias / "images").is_dir() for alias in SPLIT_ALIASES
        )
        if has_split:
            candidates.append(root)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (len(p.parts), str(p)))
    return candidates[0]


def resolve_dataset(project_root: Path, name: str) -> DatasetSpec:
    name = name.lower()
    if name == "ppe":
        return _resolve_ppe(project_root)
    if name == "jhboyo":
        return _resolve_jhboyo(project_root)
    raise ValueError(f"Unknown dataset '{name}'")


def _resolve_ppe(project_root: Path) -> DatasetSpec:
    root = project_root / "datasets" / "ppe"
    if not root.is_dir():
        raise FileNotFoundError(f"PPE dataset not found at {root}")

    yaml_path = root / "data.yaml"
    data = _read_yaml(yaml_path)
    class_names = _parse_names(data.get("names"))
    notes: List[str] = []

    declared_path = data.get("path")
    if declared_path:
        declared = Path(str(declared_path))
        if declared.resolve() != root.resolve():
            notes.append(
                "data.yaml 'path' does not match the physical dataset root; "
                "analysis uses the physical root and split directories."
            )

    if not class_names:
        class_names = ["helmet", "head", "vest"]
        notes.append("data.yaml has no usable 'names'; default PPE class names used.")

    splits: Dict[str, SplitPaths] = {}
    for alias in SPLIT_ALIASES:
        images_dir = root / alias / "images"
        labels_dir = root / alias / "labels"
        if images_dir.is_dir():
            canonical = "val" if alias == "valid" else alias
            splits[canonical] = SplitPaths(canonical, images_dir, labels_dir)

    missing = [s for s in ("train", "val", "test") if s not in splits]
    if missing:
        notes.append(f"Missing expected split(s): {', '.join(missing)}")

    return DatasetSpec(
        name="ppe",
        root=root,
        splits=splits,
        class_names=class_names,
        yaml_path=yaml_path,
        notes=notes,
    )


def _resolve_jhboyo(project_root: Path) -> DatasetSpec:
    base = project_root / "datasets" / "jhboyo"
    if not base.is_dir():
        raise FileNotFoundError(f"jhboyo dataset not found at {base}")

    root = find_jhboyo_root(base)
    if root is None:
        raise FileNotFoundError(f"No train/valid split found under {base}")

    yaml_path = root / "data.yaml"
    data = _read_yaml(yaml_path)
    class_names = _parse_names(data.get("names"))
    notes: List[str] = []

    declared_path = data.get("path")
    if declared_path:
        declared = Path(str(declared_path))
        if declared.resolve() != root.resolve():
            notes.append(
                "Original data.yaml 'path' points to a different machine "
                f"({declared_path}); analysis uses the physical root instead."
            )

    if not class_names:
        class_names = ["Helmet", "NoHelmet", "NoVest", "Vest"]
        notes.append("data.yaml has no usable 'names'; Roboflow class names used.")

    splits: Dict[str, SplitPaths] = {}
    for alias in SPLIT_ALIASES:
        images_dir = root / alias / "images"
        labels_dir = root / alias / "labels"
        if images_dir.is_dir():
            canonical = "val" if alias == "valid" else alias
            splits[canonical] = SplitPaths(canonical, images_dir, labels_dir)

    if "test" not in splits:
        notes.append("This dataset has no test split.")

    return DatasetSpec(
        name="jhboyo",
        root=root,
        splits=splits,
        class_names=class_names,
        yaml_path=yaml_path if yaml_path.exists() else None,
        notes=notes,
    )


def list_images(images_dir: Path) -> List[Path]:
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path_for(image_path: Path, images_dir: Path, labels_dir: Path) -> Path:
    relative = image_path.relative_to(images_dir)
    return labels_dir / relative.with_suffix(".txt")


def parse_label_file(
    path: Path,
    num_classes: int,
    split: str,
    image_key: str,
    tolerance: float = 1e-6,
) -> LabelParseResult:
    result = LabelParseResult()
    seen: Dict[Tuple[int, float, float, float, float], int] = {}
    box_to_class: Dict[Tuple[float, float, float, float], int] = {}

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        result.issues.append({
            "split": split, "file": image_key, "line": -1,
            "type": "unreadable_label", "detail": str(exc),
        })
        return result

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            result.invalid_lines += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "invalid_line", "detail": f"expected 5 values, got {len(parts)}",
            })
            continue

        try:
            class_id = int(float(parts[0]))
        except (TypeError, ValueError):
            result.invalid_class_ids += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "invalid_class_id", "detail": parts[0],
            })
            continue

        if class_id < 0 or class_id >= num_classes:
            result.invalid_class_ids += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "invalid_class_id",
                "detail": f"class {class_id} outside [0, {num_classes - 1}]",
            })
            continue

        try:
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except (TypeError, ValueError):
            result.invalid_boxes += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "invalid_box", "detail": "non-numeric coordinates",
            })
            continue

        if not all(math.isfinite(v) for v in (xc, yc, w, h)) or w <= 0 or h <= 0:
            result.invalid_boxes += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "invalid_box", "detail": "non-finite or non-positive size",
            })
            continue

        if (
            xc < -tolerance or xc > 1 + tolerance
            or yc < -tolerance or yc > 1 + tolerance
            or w > 1 + tolerance or h > 1 + tolerance
            or xc - w / 2 < -tolerance or xc + w / 2 > 1 + tolerance
            or yc - h / 2 < -tolerance or yc + h / 2 > 1 + tolerance
        ):
            result.out_of_bounds += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "out_of_bounds", "detail": f"box={xc:.4f},{yc:.4f},{w:.4f},{h:.4f}",
            })

        box_key = (class_id, round(xc, 6), round(yc, 6), round(w, 6), round(h, 6))
        if box_key in seen:
            result.duplicate_lines += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "duplicate_line",
                "detail": f"duplicate of line {seen[box_key]}",
            })
        else:
            seen[box_key] = line_no

        geom_key = (round(xc, 6), round(yc, 6), round(w, 6), round(h, 6))
        previous_class = box_to_class.get(geom_key)
        if previous_class is not None and previous_class != class_id:
            result.conflicting_boxes += 1
            result.issues.append({
                "split": split, "file": image_key, "line": line_no,
                "type": "conflicting_box",
                "detail": f"same box labelled class {previous_class} and {class_id}",
            })
        else:
            box_to_class[geom_key] = class_id

        result.records.append(
            LabelRecord(class_id, xc, yc, w, h, line_no)
        )

    return result
