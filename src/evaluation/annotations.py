"""Annotation-pack loading, validation, and completion statistics."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

DETECTION_CLASSES = ("person", "helmet", "head", "vest")
DETECTION_CLASS_IDS = {
    name: index for index, name in enumerate(DETECTION_CLASSES)
}
PPE_CLASSES = ("helmet", "head", "vest")
SPLITS = ("development", "heldout")
MIN_SPLIT_GAP_FRAMES = 15
WORKER_STATES = ("PRESENT", "POTENTIAL_MISSING", "UNCERTAIN")
ASSOCIATION_STATUSES = ("correct", "wrong_worker", "missed", "unlabelable")
ALERT_LABELS = ("supported", "unsupported", "unlabelable")
BOOLEAN_VALUES = {
    "true": True,
    "1": True,
    "yes": True,
    "false": False,
    "0": False,
    "no": False,
}

MANIFEST_FIELDS = (
    "sample_id",
    "video",
    "video_key",
    "source_video",
    "frame_index",
    "timestamp_seconds",
    "width",
    "height",
    "fps",
    "frame_path",
    "secondary_frame_path",
    "double_annotation",
    "split",
    "sampling_reason",
    "strata",
    "alert_ids",
    "person_count",
    "ppe_count",
    "max_person_height_px",
    "median_person_height_px",
    "max_person_height_ratio",
    "edge_touch",
    "crowded",
    "brightness_mean",
    "brightness_class",
    "status",
)

SEQUENCE_FIELDS = (
    "sequence_id",
    "video",
    "video_key",
    "source_video",
    "start_frame",
    "end_frame",
    "start_time_seconds",
    "end_time_seconds",
    "duration_seconds",
    "fps",
    "frames",
    "focus",
    "split",
    "clip_path",
    "clip_bytes",
    "notes",
)

WORKER_STATE_FIELDS = (
    "sample_id",
    "frame_index",
    "person_index",
    "worker_id",
    "helmet_state",
    "vest_state",
    "head_visible",
    "torso_visible",
    "notes",
)

ASSOCIATION_FIELDS = (
    "sample_id",
    "frame_index",
    "person_index",
    "item_class",
    "item_index",
    "status",
    "notes",
)

TRACK_FIELDS = (
    "sequence_id",
    "frame_index",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "ignore",
    "notes",
)

ALERT_FIELDS = (
    "alert_id",
    "video",
    "start_frame",
    "end_frame",
    "start_time_seconds",
    "end_time_seconds",
    "potential_types",
    "worker_ids",
    "observations",
    "potential_observations",
    "label",
    "notes",
)


@dataclass
class AnnotationIssue:
    severity: str
    target: str
    message: str
    path: str = ""
    sample_id: str = ""
    row: int | None = None

    def to_dict(self) -> dict:
        payload = {
            "severity": self.severity,
            "target": self.target,
            "message": self.message,
            "path": self.path,
        }
        if self.sample_id:
            payload["sample_id"] = self.sample_id
        if self.row is not None:
            payload["row"] = int(self.row)
        return payload


@dataclass
class DetectionLabel:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def class_name(self) -> str:
        return DETECTION_CLASSES[self.class_id]

    @property
    def xyxy(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict:
        return {
            "cls": self.class_id,
            "class_name": self.class_name,
            "xyxy": [round(value, 4) for value in self.xyxy],
            "area": round(self.area, 4),
        }


@dataclass
class AnnotationPack:
    root: Path
    manifest: list[dict] = field(default_factory=list)
    sequences: list[dict] = field(default_factory=list)
    detection_labels: dict[str, list[DetectionLabel]] = field(
        default_factory=dict
    )
    worker_rows: dict[str, list[dict]] = field(default_factory=dict)
    association_rows: dict[str, list[dict]] = field(default_factory=dict)
    track_rows: dict[str, list[dict]] = field(default_factory=dict)
    alert_rows: list[dict] = field(default_factory=list)
    issues: list[AnnotationIssue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def errors(self) -> list[AnnotationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[AnnotationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def add_issue(
        self,
        severity: str,
        target: str,
        message: str,
        *,
        path: Path | str | None = None,
        sample_id: str = "",
        row: int | None = None,
    ) -> None:
        self.issues.append(
            AnnotationIssue(
                severity=severity,
                target=target,
                message=message,
                path=str(path) if path is not None else "",
                sample_id=sample_id,
                row=row,
            )
        )

    def to_dict(self) -> dict:
        return {
            "root": str(self.root),
            "manifest_samples": len(self.manifest),
            "sequences": len(self.sequences),
            "detection_label_files": len(self.detection_labels),
            "worker_state_rows": sum(
                len(rows) for rows in self.worker_rows.values()
            ),
            "association_rows": sum(
                len(rows) for rows in self.association_rows.values()
            ),
            "track_rows": sum(len(rows) for rows in self.track_rows.values()),
            "alert_rows": len(self.alert_rows),
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "stats": self.stats,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        rows = [dict(row) for row in reader]
    return fields, rows


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_bool(value, default: bool | None = None) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    normalized = str(value).strip().lower()
    if normalized in BOOLEAN_VALUES:
        return BOOLEAN_VALUES[normalized]
    return default


def parse_int(value, default: int | None = None) -> int | None:
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def parse_float(value, default: float | None = None) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(str(value))
    except (TypeError, ValueError):
        return default


def load_manifest(root: Path) -> tuple[list[dict], list[str]]:
    fields, rows = read_csv(root / "annotation_manifest.csv")
    return rows, fields


def load_sequences(root: Path) -> tuple[list[dict], list[str]]:
    fields, rows = read_csv(root / "sequence_manifest.csv")
    return rows, fields


def load_yolo_labels(
    path: Path,
    width: float,
    height: float,
    *,
    allowed_class_ids: Iterable[int] = range(len(DETECTION_CLASSES)),
    clip: bool = True,
) -> tuple[list[DetectionLabel], list[str]]:
    allowed = {int(value) for value in allowed_class_ids}
    labels: list[DetectionLabel] = []
    errors: list[str] = []
    if not path.is_file():
        return labels, errors

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="ignore").splitlines(),
        start=1,
    ):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            errors.append(f"line {line_number}: expected at least 5 values")
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, bw, bh = (float(value) for value in parts[1:5])
        except ValueError:
            errors.append(f"line {line_number}: non-numeric value")
            continue
        if class_id not in allowed:
            errors.append(
                f"line {line_number}: class id {class_id} is not allowed"
            )
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            errors.append(
                f"line {line_number}: center is outside normalized bounds"
            )
            continue
        if bw <= 0.0 or bh <= 0.0:
            errors.append(
                f"line {line_number}: width and height must be positive"
            )
            continue
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        if clip:
            x1 = max(0.0, min(width, x1))
            y1 = max(0.0, min(height, y1))
            x2 = max(0.0, min(width, x2))
            y2 = max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            errors.append(
                f"line {line_number}: box has zero area after clipping"
            )
            continue
        labels.append(
            DetectionLabel(
                class_id=class_id,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return labels, errors


def _check_header(
    pack: AnnotationPack,
    target: str,
    path: Path,
    fields: Sequence[str],
    expected: Sequence[str],
) -> bool:
    if not path.is_file():
        pack.add_issue(
            "warning",
            target,
            "file is missing; this target is not annotated yet",
            path=path,
        )
        return False
    missing = [name for name in expected if name not in fields]
    if missing:
        pack.add_issue(
            "error",
            target,
            f"missing required columns: {', '.join(missing)}",
            path=path,
        )
        return False
    return True


def _manifest_index(pack: AnnotationPack) -> dict[str, dict]:
    return {
        str(row.get("sample_id", "")): row
        for row in pack.manifest
        if row.get("sample_id")
    }


def _load_detection_labels(pack: AnnotationPack) -> None:
    detection_root = pack.root / "annotations" / "detection"
    if not detection_root.exists():
        pack.add_issue(
            "warning",
            "detection",
            "detection annotation directory is missing",
            path=detection_root,
        )
        return

    by_video: dict[str, set[str]] = defaultdict(set)
    for row in pack.manifest:
        by_video[str(row.get("video_key", ""))].add(
            str(row.get("sample_id", ""))
        )

    for video_key, expected_samples in sorted(by_video.items()):
        video_dir = detection_root / video_key
        if not video_dir.is_dir():
            pack.add_issue(
                "warning",
                "detection",
                "video annotation directory is missing",
                path=video_dir,
            )
            continue
        present = {
            path.stem
            for path in video_dir.glob("*.txt")
            if path.is_file()
        }
        unknown = sorted(present - expected_samples)
        for sample_id in unknown[:20]:
            pack.add_issue(
                "warning",
                "detection",
                "label file does not match a manifest sample",
                path=video_dir / f"{sample_id}.txt",
                sample_id=sample_id,
            )
        if len(unknown) > 20:
            pack.add_issue(
                "warning",
                "detection",
                f"{len(unknown) - 20} additional unknown label files",
                path=video_dir,
            )

    manifest = _manifest_index(pack)
    for sample_id, row in manifest.items():
        path = (
            detection_root
            / str(row.get("video_key", ""))
            / f"{sample_id}.txt"
        )
        if not path.is_file():
            continue
        width = float(parse_float(row.get("width"), 0.0) or 0.0)
        height = float(parse_float(row.get("height"), 0.0) or 0.0)
        if width <= 0.0 or height <= 0.0:
            pack.add_issue(
                "error",
                "detection",
                "manifest width/height must be positive",
                path=path,
                sample_id=sample_id,
            )
            continue
        labels, errors = load_yolo_labels(path, width, height)
        pack.detection_labels[sample_id] = labels
        for message in errors:
            pack.add_issue(
                "error",
                "detection",
                message,
                path=path,
                sample_id=sample_id,
            )


def _load_worker_states(pack: AnnotationPack) -> None:
    root = pack.root / "annotations" / "worker_state"
    if not root.exists():
        pack.add_issue(
            "warning",
            "worker_state",
            "worker_state directory is missing",
            path=root,
        )
        return
    for video_key in sorted({str(row.get("video_key", "")) for row in pack.manifest}):
        path = root / f"{video_key}.csv"
        fields, rows = _read_optional_csv(pack, "worker_state", path)
        if fields is None:
            continue
        if not _check_header(
            pack,
            "worker_state",
            path,
            fields,
            WORKER_STATE_FIELDS,
        ):
            continue
        pack.worker_rows[video_key] = rows


def _load_associations(pack: AnnotationPack) -> None:
    root = pack.root / "annotations" / "association"
    if not root.exists():
        pack.add_issue(
            "warning",
            "association",
            "association directory is missing",
            path=root,
        )
        return
    for video_key in sorted({str(row.get("video_key", "")) for row in pack.manifest}):
        path = root / f"{video_key}.csv"
        fields, rows = _read_optional_csv(pack, "association", path)
        if fields is None:
            continue
        if not _check_header(
            pack,
            "association",
            path,
            fields,
            ASSOCIATION_FIELDS,
        ):
            continue
        pack.association_rows[video_key] = rows


def _load_tracks(pack: AnnotationPack) -> None:
    root = pack.root / "annotations" / "tracks"
    if not root.exists():
        pack.add_issue(
            "warning",
            "tracks",
            "tracks directory is missing",
            path=root,
        )
        return
    for video_key in sorted({str(row.get("video_key", "")) for row in pack.manifest}):
        path = root / f"{video_key}.csv"
        fields, rows = _read_optional_csv(pack, "tracks", path)
        if fields is None:
            continue
        if not _check_header(
            pack,
            "tracks",
            path,
            fields,
            TRACK_FIELDS,
        ):
            continue
        pack.track_rows[video_key] = rows


def _read_optional_csv(
    pack: AnnotationPack,
    target: str,
    path: Path,
) -> tuple[list[str] | None, list[dict]]:
    if not path.is_file():
        pack.add_issue(
            "warning",
            target,
            "file is missing; this target is not annotated yet",
            path=path,
        )
        return None, []
    try:
        return read_csv(path)
    except OSError as exc:
        pack.add_issue(
            "error",
            target,
            f"could not read file: {exc}",
            path=path,
        )
        return None, []


def _load_alerts(pack: AnnotationPack) -> None:
    path = pack.root / "annotations" / "alerts" / "alert_review.csv"
    fields, rows = _read_optional_csv(pack, "alerts", path)
    if fields is None:
        return
    if not _check_header(pack, "alerts", path, fields, ALERT_FIELDS):
        return
    pack.alert_rows = rows


def _validate_manifest(pack: AnnotationPack, fields: Sequence[str]) -> None:
    missing = [name for name in MANIFEST_FIELDS if name not in fields]
    if missing:
        pack.add_issue(
            "error",
            "manifest",
            f"missing required columns: {', '.join(missing)}",
            path=pack.root / "annotation_manifest.csv",
        )
        return

    seen_ids: set[str] = set()
    seen_frames: set[tuple[str, int]] = set()
    per_video: Counter = Counter()
    per_split: Counter = Counter()
    per_video_split: dict[str, Counter] = defaultdict(Counter)
    double_per_video: Counter = Counter()
    frame_keys: dict[str, set[tuple[str, int]]] = defaultdict(set)
    frames_by_video_split: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for row_number, row in enumerate(pack.manifest, start=2):
        sample_id = str(row.get("sample_id", "")).strip()
        video_key = str(row.get("video_key", "")).strip()
        split = str(row.get("split", "")).strip()
        frame_index = parse_int(row.get("frame_index"), None)
        width = parse_float(row.get("width"), None)
        height = parse_float(row.get("height"), None)

        if not sample_id:
            pack.add_issue(
                "error", "manifest", "empty sample_id", row=row_number
            )
            continue
        if sample_id in seen_ids:
            pack.add_issue(
                "error",
                "manifest",
                "duplicate sample_id",
                sample_id=sample_id,
                row=row_number,
            )
        seen_ids.add(sample_id)
        if not video_key:
            pack.add_issue(
                "error",
                "manifest",
                "empty video_key",
                sample_id=sample_id,
                row=row_number,
            )
        if split not in SPLITS:
            pack.add_issue(
                "error",
                "manifest",
                f"invalid split '{split}'",
                sample_id=sample_id,
                row=row_number,
            )
        if frame_index is None or frame_index < 0:
            pack.add_issue(
                "error",
                "manifest",
                "frame_index must be a non-negative integer",
                sample_id=sample_id,
                row=row_number,
            )
        if width is None or width <= 0 or height is None or height <= 0:
            pack.add_issue(
                "error",
                "manifest",
                "width and height must be positive",
                sample_id=sample_id,
                row=row_number,
            )

        key = (video_key, frame_index if frame_index is not None else -1)
        if key in seen_frames:
            pack.add_issue(
                "warning",
                "manifest",
                "duplicate video/frame sample",
                sample_id=sample_id,
                row=row_number,
            )
        seen_frames.add(key)
        if frame_index is not None:
            frame_keys[split].add((video_key, frame_index))
            frames_by_video_split[video_key][split].append(frame_index)

        frame_path = str(row.get("frame_path", "")).strip()
        if not frame_path:
            pack.add_issue(
                "error",
                "manifest",
                "empty frame_path",
                sample_id=sample_id,
                row=row_number,
            )
        elif not (pack.root / frame_path).is_file():
            pack.add_issue(
                "error",
                "manifest",
                "frame image is missing",
                path=pack.root / frame_path,
                sample_id=sample_id,
                row=row_number,
            )

        double = parse_bool(row.get("double_annotation"), False)
        if double is None:
            pack.add_issue(
                "error",
                "manifest",
                "double_annotation must be a boolean",
                sample_id=sample_id,
                row=row_number,
            )
            double = False
        if double:
            double_per_video[video_key] += 1
            secondary = str(row.get("secondary_frame_path", "")).strip()
            if not secondary:
                pack.add_issue(
                    "error",
                    "manifest",
                    "double-annotation sample has no secondary frame",
                    sample_id=sample_id,
                    row=row_number,
                )
            elif not (pack.root / secondary).is_file():
                pack.add_issue(
                    "error",
                    "manifest",
                    "secondary frame image is missing",
                    path=pack.root / secondary,
                    sample_id=sample_id,
                    row=row_number,
                )

        per_video[video_key] += 1
        per_split[split] += 1
        per_video_split[video_key][split] += 1

    for video_key in sorted(per_video):
        if per_video[video_key] != 60:
            pack.add_issue(
                "warning",
                "manifest",
                f"expected 60 samples for {video_key}, found {per_video[video_key]}",
            )
        if double_per_video[video_key] != 10:
            pack.add_issue(
                "warning",
                "manifest",
                f"expected 10 double-annotation samples for {video_key}, found {double_per_video[video_key]}",
            )

    for split in SPLITS:
        if split not in per_split:
            pack.add_issue(
                "error", "manifest", f"split '{split}' has no samples"
            )

    alternative = {
        "development": "heldout",
        "heldout": "development",
    }
    for split, frames in frame_keys.items():
        other = alternative.get(split)
        if other is None:
            continue
        overlap = frames & frame_keys.get(other, set())
        if overlap:
            pack.add_issue(
                "error",
                "split_leak",
                f"{len(overlap)} exact video/frame indices occur in both development and heldout",
            )

    shared_videos: list[str] = []
    split_gaps: dict[str, int] = {}
    for video_key in sorted(frames_by_video_split):
        dev = sorted(frames_by_video_split[video_key].get("development", []))
        heldout = sorted(frames_by_video_split[video_key].get("heldout", []))
        if not dev or not heldout:
            continue
        shared_videos.append(video_key)
        merged = [(frame, "development") for frame in dev]
        merged.extend((frame, "heldout") for frame in heldout)
        merged.sort()
        boundary_gaps = [
            right[0] - left[0]
            for left, right in zip(merged, merged[1:])
            if left[1] != right[1]
        ]
        if not boundary_gaps:
            continue
        min_gap = min(boundary_gaps)
        split_gaps[video_key] = min_gap
        if min_gap < MIN_SPLIT_GAP_FRAMES:
            pack.add_issue(
                "error",
                "split_leak",
                f"{video_key} development and heldout samples are only "
                f"{min_gap} frame(s) apart; minimum guard is "
                f"{MIN_SPLIT_GAP_FRAMES}",
            )

    pack.stats["manifest"] = {
        "samples": len(pack.manifest),
        "per_video": dict(sorted(per_video.items())),
        "per_split": dict(sorted(per_split.items())),
        "per_video_split": {
            key: dict(sorted(value.items()))
            for key, value in sorted(per_video_split.items())
        },
        "double_per_video": dict(sorted(double_per_video.items())),
        "split_strategy": "within_video_contiguous_heldout_block",
        "split_guard_frames": MIN_SPLIT_GAP_FRAMES,
        "shared_videos": shared_videos,
        "min_cross_split_gap": split_gaps,
    }


def _validate_sequences(pack: AnnotationPack, fields: Sequence[str]) -> None:
    if not fields:
        pack.add_issue(
            "warning",
            "sequences",
            "sequence manifest is empty",
            path=pack.root / "sequence_manifest.csv",
        )
        return
    missing = [name for name in SEQUENCE_FIELDS if name not in fields]
    if missing:
        pack.add_issue(
            "error",
            "sequences",
            f"missing required columns: {', '.join(missing)}",
            path=pack.root / "sequence_manifest.csv",
        )
        return

    seen: set[str] = set()
    per_split: Counter = Counter()
    frames_by_video: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for row_number, row in enumerate(pack.sequences, start=2):
        sequence_id = str(row.get("sequence_id", "")).strip()
        video_key = str(row.get("video_key", "")).strip()
        split = str(row.get("split", "")).strip()
        start = parse_int(row.get("start_frame"), None)
        end = parse_int(row.get("end_frame"), None)
        if not sequence_id:
            pack.add_issue(
                "error", "sequences", "empty sequence_id", row=row_number
            )
            continue
        if sequence_id in seen:
            pack.add_issue(
                "error",
                "sequences",
                "duplicate sequence_id",
                row=row_number,
            )
        seen.add(sequence_id)
        if split not in SPLITS:
            pack.add_issue(
                "error",
                "sequences",
                f"invalid split '{split}'",
                row=row_number,
            )
        per_split[split] += 1
        if start is None or end is None or start < 0 or end < start:
            pack.add_issue(
                "error",
                "sequences",
                "invalid start_frame/end_frame",
                row=row_number,
            )
            continue
        frames_by_video[video_key].append((start, end, split, sequence_id))

    for video_key, intervals in frames_by_video.items():
        for index, (start_a, end_a, split_a, sequence_a) in enumerate(intervals):
            for start_b, end_b, split_b, sequence_b in intervals[index + 1 :]:
                if split_a == split_b:
                    continue
                if start_a <= end_b and start_b <= end_a:
                    pack.add_issue(
                        "error",
                        "split_leak",
                        f"sequences {sequence_a} and {sequence_b} overlap across splits",
                    )
                    continue
                gap = max(start_a, start_b) - min(end_a, end_b) - 1
                if gap < MIN_SPLIT_GAP_FRAMES:
                    pack.add_issue(
                        "error",
                        "split_leak",
                        f"sequences {sequence_a} and {sequence_b} are only "
                        f"{gap} frame(s) apart; minimum guard is "
                        f"{MIN_SPLIT_GAP_FRAMES}",
                    )

    for row_number, row in enumerate(pack.sequences, start=2):
        sequence_id = str(row.get("sequence_id", "")).strip()
        video_key = str(row.get("video_key", "")).strip()
        split = str(row.get("split", "")).strip()
        start = parse_int(row.get("start_frame"), None)
        end = parse_int(row.get("end_frame"), None)
        if not sequence_id or start is None or end is None or start > end:
            continue
        mismatches = []
        for sample in pack.manifest:
            if str(sample.get("video_key", "")).strip() != video_key:
                continue
            frame_index = parse_int(sample.get("frame_index"), None)
            sample_split = str(sample.get("split", "")).strip()
            if (
                frame_index is not None
                and start <= frame_index <= end
                and sample_split != split
            ):
                mismatches.append(
                    f"{sample.get('sample_id', '')}={sample_split}"
                )
        if mismatches:
            pack.add_issue(
                "error",
                "split_leak",
                f"sequence {sequence_id} is {split} but contains "
                f"{len(mismatches)} cross-split sample(s): "
                + ", ".join(mismatches[:5]),
                row=row_number,
            )

    pack.stats["sequences"] = {
        "count": len(pack.sequences),
        "per_split": dict(sorted(per_split.items())),
        "split_guard_frames": MIN_SPLIT_GAP_FRAMES,
    }


def _validate_worker_rows(pack: AnnotationPack, manifest: dict[str, dict]) -> None:
    total_rows = 0
    by_split: Counter = Counter()
    by_state: Counter = Counter()
    seen: set[tuple[str, int]] = set()
    for video_key, rows in pack.worker_rows.items():
        for row_number, row in enumerate(rows, start=2):
            sample_id = str(row.get("sample_id", "")).strip()
            person_index = parse_int(row.get("person_index"), None)
            total_rows += 1
            manifest_row = manifest.get(sample_id)
            if manifest_row is None:
                pack.add_issue(
                    "error",
                    "worker_state",
                    "sample_id is not in the manifest",
                    path=pack.root / "annotations" / "worker_state" / f"{video_key}.csv",
                    sample_id=sample_id,
                    row=row_number,
                )
                continue
            by_split[str(manifest_row.get("split", ""))] += 1
            if person_index is None or person_index < 1:
                pack.add_issue(
                    "error",
                    "worker_state",
                    "person_index must be a positive integer",
                    sample_id=sample_id,
                    row=row_number,
                )
            key = (sample_id, person_index or -1)
            if key in seen:
                pack.add_issue(
                    "warning",
                    "worker_state",
                    "duplicate sample_id/person_index",
                    sample_id=sample_id,
                    row=row_number,
                )
            seen.add(key)
            for field_name in ("helmet_state", "vest_state"):
                value = str(row.get(field_name, "")).strip().upper()
                if value and value not in WORKER_STATES:
                    pack.add_issue(
                        "error",
                        "worker_state",
                        f"{field_name} has invalid value '{value}'",
                        sample_id=sample_id,
                        row=row_number,
                    )
                by_state[value] += 1
            for field_name in ("head_visible", "torso_visible"):
                value = row.get(field_name)
                if value not in (None, "") and parse_bool(value) is None:
                    pack.add_issue(
                        "error",
                        "worker_state",
                        f"{field_name} must be a boolean",
                        sample_id=sample_id,
                        row=row_number,
                    )
            labels = pack.detection_labels.get(sample_id, [])
            person_count = sum(1 for label in labels if label.class_id == 0)
            if person_index is not None and labels and person_index > person_count:
                pack.add_issue(
                    "warning",
                    "worker_state",
                    "person_index exceeds labeled person count",
                    sample_id=sample_id,
                    row=row_number,
                )

    pack.stats["worker_state"] = {
        "rows": total_rows,
        "per_split": dict(sorted(by_split.items())),
        "state_counts": dict(sorted(by_state.items())),
    }


def _validate_association_rows(
    pack: AnnotationPack,
    manifest: dict[str, dict],
) -> None:
    total_rows = 0
    by_status: Counter = Counter()
    by_split: Counter = Counter()
    for video_key, rows in pack.association_rows.items():
        for row_number, row in enumerate(rows, start=2):
            sample_id = str(row.get("sample_id", "")).strip()
            manifest_row = manifest.get(sample_id)
            total_rows += 1
            if manifest_row is None:
                pack.add_issue(
                    "error",
                    "association",
                    "sample_id is not in the manifest",
                    sample_id=sample_id,
                    row=row_number,
                )
                continue
            by_split[str(manifest_row.get("split", ""))] += 1
            status = str(row.get("status", "")).strip()
            if status not in ASSOCIATION_STATUSES:
                pack.add_issue(
                    "error",
                    "association",
                    f"invalid status '{status}'",
                    sample_id=sample_id,
                    row=row_number,
                )
            by_status[status] += 1
            item_class = str(row.get("item_class", "")).strip().lower()
            if item_class and item_class not in PPE_CLASSES:
                pack.add_issue(
                    "error",
                    "association",
                    f"invalid item_class '{item_class}'",
                    sample_id=sample_id,
                    row=row_number,
                )
            for field_name in ("person_index", "item_index"):
                value = parse_int(row.get(field_name), None)
                if value is None or value < 1:
                    pack.add_issue(
                        "error",
                        "association",
                        f"{field_name} must be a positive integer",
                        sample_id=sample_id,
                        row=row_number,
                    )

    pack.stats["association"] = {
        "rows": total_rows,
        "per_split": dict(sorted(by_split.items())),
        "status_counts": dict(sorted(by_status.items())),
    }


def _validate_track_rows(pack: AnnotationPack) -> None:
    sequences = {
        str(row.get("sequence_id", "")): row for row in pack.sequences
    }
    total_rows = 0
    track_ids: set[int] = set()
    per_split: Counter = Counter()
    frames: set[tuple[str, int, int]] = set()
    for video_key, rows in pack.track_rows.items():
        for row_number, row in enumerate(rows, start=2):
            sequence_id = str(row.get("sequence_id", "")).strip()
            frame_index = parse_int(row.get("frame_index"), None)
            track_id = parse_int(row.get("track_id"), None)
            total_rows += 1
            sequence = sequences.get(sequence_id)
            if sequence is None:
                pack.add_issue(
                    "error",
                    "tracks",
                    "sequence_id is not in the sequence manifest",
                    sample_id=sequence_id,
                    row=row_number,
                )
            else:
                per_split[str(sequence.get("split", ""))] += 1
                start = parse_int(sequence.get("start_frame"), None)
                end = parse_int(sequence.get("end_frame"), None)
                if (
                    frame_index is not None
                    and start is not None
                    and end is not None
                    and not (start <= frame_index <= end)
                ):
                    pack.add_issue(
                        "warning",
                        "tracks",
                        "frame_index is outside the sequence range",
                        sample_id=sequence_id,
                        row=row_number,
                    )
            if track_id is None or track_id < 1:
                pack.add_issue(
                    "error",
                    "tracks",
                    "track_id must be a positive integer",
                    sample_id=sequence_id,
                    row=row_number,
                )
            else:
                track_ids.add(track_id)
            coords = [
                parse_float(row.get(name), None)
                for name in ("x1", "y1", "x2", "y2")
            ]
            if any(value is None for value in coords):
                pack.add_issue(
                    "error",
                    "tracks",
                    "x1/y1/x2/y2 must be numeric",
                    sample_id=sequence_id,
                    row=row_number,
                )
            elif coords[2] <= coords[0] or coords[3] <= coords[1]:
                pack.add_issue(
                    "error",
                    "tracks",
                    "track box has zero or negative area",
                    sample_id=sequence_id,
                    row=row_number,
                )
            ignore = row.get("ignore")
            if ignore not in (None, "") and parse_bool(ignore) is None:
                pack.add_issue(
                    "error",
                    "tracks",
                    "ignore must be a boolean",
                    sample_id=sequence_id,
                    row=row_number,
                )
            if frame_index is not None:
                key = (sequence_id, frame_index, track_id or -1)
                if key in frames:
                    pack.add_issue(
                        "warning",
                        "tracks",
                        "duplicate sequence/frame/track row",
                        sample_id=sequence_id,
                        row=row_number,
                    )
                frames.add(key)

    pack.stats["tracks"] = {
        "rows": total_rows,
        "track_ids": len(track_ids),
        "sequences_with_rows": len(pack.track_rows),
        "per_split": dict(sorted(per_split.items())),
    }


def _validate_alert_rows(pack: AnnotationPack) -> None:
    total_rows = len(pack.alert_rows)
    labels: Counter = Counter()
    seen: set[tuple[str, str]] = set()
    for row_number, row in enumerate(pack.alert_rows, start=2):
        alert_id = str(row.get("alert_id", "")).strip()
        video = Path(str(row.get("video", "")).strip()).name
        label = str(row.get("label", "")).strip().lower()
        if not alert_id:
            pack.add_issue(
                "error", "alerts", "empty alert_id", row=row_number
            )
            continue
        key = (video, alert_id)
        if key in seen:
            pack.add_issue(
                "error",
                "alerts",
                "duplicate alert_id within video",
                sample_id=alert_id,
                row=row_number,
            )
        seen.add(key)
        if label and label not in ALERT_LABELS:
            pack.add_issue(
                "error",
                "alerts",
                f"invalid label '{label}'",
                sample_id=alert_id,
                row=row_number,
            )
        labels[label or "unlabeled"] += 1
    pack.stats["alerts"] = {
        "rows": total_rows,
        "labels": dict(sorted(labels.items())),
        "labeled": total_rows - labels.get("unlabeled", 0),
    }


def _completion_stats(pack: AnnotationPack) -> None:
    manifest = _manifest_index(pack)
    total = len(pack.manifest)
    detection_present = len(pack.detection_labels)
    detection_nonempty = sum(
        1 for labels in pack.detection_labels.values() if labels
    )
    worker_samples = {
        str(row.get("sample_id", ""))
        for rows in pack.worker_rows.values()
        for row in rows
    }
    association_samples = {
        str(row.get("sample_id", ""))
        for rows in pack.association_rows.values()
        for row in rows
    }
    detection_by_split: Counter = Counter()
    detection_present_by_split: Counter = Counter()
    detection_nonempty_by_split: Counter = Counter()
    for sample_id, row in manifest.items():
        split = str(row.get("split", ""))
        detection_by_split[split] += 1
        if sample_id in pack.detection_labels:
            detection_present_by_split[split] += 1
            if pack.detection_labels[sample_id]:
                detection_nonempty_by_split[split] += 1

    def ratio(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 6) if denominator else 0.0

    pack.stats["completion"] = {
        "manifest_samples": total,
        "detection_files_present": detection_present,
        "detection_files_nonempty": detection_nonempty,
        "detection_files_missing": total - detection_present,
        "detection_sample_completion": ratio(detection_present, total),
        "detection_nonempty_completion": ratio(detection_nonempty, total),
        "worker_state_samples": len(worker_samples),
        "worker_state_sample_completion": ratio(len(worker_samples), total),
        "association_samples": len(association_samples),
        "association_sample_completion": ratio(len(association_samples), total),
        "alerts_labeled": pack.stats.get("alerts", {}).get("labeled", 0),
        "alerts_total": pack.stats.get("alerts", {}).get("rows", 0),
        "by_split": {
            split: {
                "samples": detection_by_split[split],
                "detection_files_present": detection_present_by_split[split],
                "detection_files_nonempty": detection_nonempty_by_split[split],
                "detection_sample_completion": ratio(
                    detection_present_by_split[split],
                    detection_by_split[split],
                ),
                "detection_nonempty_completion": ratio(
                    detection_nonempty_by_split[split],
                    detection_by_split[split],
                ),
            }
            for split in sorted(detection_by_split)
        },
    }


def validate_annotation_pack(root: Path | str) -> AnnotationPack:
    root = Path(root).resolve()
    pack = AnnotationPack(root=root)
    if not root.is_dir():
        pack.add_issue(
            "error",
            "manifest",
            "annotation pack root does not exist",
            path=root,
        )
        return pack

    try:
        manifest, manifest_fields = load_manifest(root)
    except FileNotFoundError:
        pack.add_issue(
            "error",
            "manifest",
            "annotation_manifest.csv is missing",
            path=root / "annotation_manifest.csv",
        )
        return pack
    except OSError as exc:
        pack.add_issue(
            "error",
            "manifest",
            f"could not read manifest: {exc}",
            path=root / "annotation_manifest.csv",
        )
        return pack

    pack.manifest = manifest
    _validate_manifest(pack, manifest_fields)

    try:
        sequences, sequence_fields = load_sequences(root)
    except FileNotFoundError:
        pack.add_issue(
            "error",
            "sequences",
            "sequence_manifest.csv is missing",
            path=root / "sequence_manifest.csv",
        )
        sequences, sequence_fields = [], []
    except OSError as exc:
        pack.add_issue(
            "error",
            "sequences",
            f"could not read sequences: {exc}",
            path=root / "sequence_manifest.csv",
        )
        sequences, sequence_fields = [], []
    pack.sequences = sequences
    _validate_sequences(pack, sequence_fields)

    _load_detection_labels(pack)
    _load_worker_states(pack)
    _load_associations(pack)
    _load_tracks(pack)
    _load_alerts(pack)

    manifest_index = _manifest_index(pack)
    _validate_worker_rows(pack, manifest_index)
    _validate_association_rows(pack, manifest_index)
    _validate_track_rows(pack)
    _validate_alert_rows(pack)
    _completion_stats(pack)

    expected_alert_total = 25
    alerts_total = pack.stats.get("alerts", {}).get("rows", 0)
    if alerts_total and alerts_total != expected_alert_total:
        pack.add_issue(
            "warning",
            "alerts",
            f"expected {expected_alert_total} Phase 8 alerts, found {alerts_total}",
        )

    return pack


def annotation_status_summary(pack: AnnotationPack) -> list[dict]:
    rows = []
    for issue in pack.issues:
        rows.append(issue.to_dict())
    return rows
