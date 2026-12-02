"""Phase 9 controlled detection-robustness experiments without manual labels.

The runner keeps the production pipeline and baseline outputs untouched. It
writes only under ``outputs/phase9_robustness`` by default and evaluates one
major change at a time on the same four videos.

No ground truth exists for these videos. Every metric here is operational or
label-independent; extra detections are candidate detections, not confirmed
true positives.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase8_independent_testing import (
    analyze_result,
    find_videos,
    flatten_summary,
    inspect_video,
    safe_stem,
    write_csv,
    write_json,
)
from src.association import AssociationConfig
from src.detection.pipeline import (
    COCO_PERSON_CLASS_ID,
    PPE_CLASS_NAMES,
    Detection,
    DetectionConfig,
    ImageDetectionResult,
    ModelLoadError,
    _load_detector,
    resolve_device,
)
from src.video.pipeline import process_video
from src.video.temporal import TemporalConfig
from src.video.types import VideoConfig
from src.violation import ViolationConfig

DEFAULT_VIDEO_DIR = PROJECT_ROOT / "datasets" / "independent_testing"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase9_robustness"
DEFAULT_PERSON_MODEL = PROJECT_ROOT / "yolov8n.pt"
DEFAULT_PPE_MODEL = (
    PROJECT_ROOT
    / "runs"
    / "site_sentinel"
    / "yolov8n_ppe"
    / "weights"
    / "best.pt"
)

PERSON_CONF = 0.35
PPE_CONF = 0.25
ASSOCIATION_SCORE = 0.58
PPE_EVIDENCE_CONF = 0.25
TEMPORAL_HISTORY = 15
TEMPORAL_RESET_AFTER_LOST = 30
TEMPORAL_MIN_OBSERVATIONS = 3
TEMPORAL_MIN_RATIO = 0.60
TEMPORAL_CLEAR_CONFIRM = 2

CONTENT_TYPES = {
    "vid1.mp4": "construction_multi_view",
    "vid2.mp4": "construction_aerial",
    "vid3.mp4": "construction_structural_steel",
    "vid 4.mp4": "construction_night_concrete",
    "vid_4.mp4": "construction_night_concrete",
}


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    person_imgsz: int = 640
    ppe_imgsz: int = 640
    person_conf: float = PERSON_CONF
    ppe_conf: float = PPE_CONF
    person_iou: float = 0.70
    ppe_iou: float = 0.70
    tiled_person: bool = False
    tile_grid: int = 2
    tile_overlap: float = 0.10
    tile_global_nms_iou: float = 0.50
    ppe_crop: bool = False
    ppe_crop_padding: float = 0.15
    ppe_crop_min_person_height: float = 16.0
    ppe_crop_include_full: bool = True
    ppe_crop_nms_iou: float = 0.55
    ppe_crop_max_persons: int = 12
    clahe: bool = False
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    tracker: str = "bytetrack.yaml"
    association_accept: float = ASSOCIATION_SCORE
    device: str = "auto"
    max_det: int = 300

    def to_dict(self) -> dict:
        return asdict(self)


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "baseline": ExperimentConfig(
        name="baseline",
        description="Unchanged Phase 8 configuration.",
    ),
    "person960": ExperimentConfig(
        name="person960",
        description="Person detector at 960; PPE and tracker unchanged.",
        person_imgsz=960,
    ),
    "person1280": ExperimentConfig(
        name="person1280",
        description="Person detector at 1280; PPE and tracker unchanged.",
        person_imgsz=1280,
    ),
    "tile640": ExperimentConfig(
        name="tile640",
        description=(
            "2x2 overlapping 640 person tiles with global NMS and ByteTrack; "
            "PPE unchanged."
        ),
        tiled_person=True,
    ),
    "ppe960": ExperimentConfig(
        name="ppe960",
        description="PPE detector at 960; person and tracker unchanged.",
        ppe_imgsz=960,
    ),
    "ppe_crop": ExperimentConfig(
        name="ppe_crop",
        description=(
            "Full-frame PPE at 640 plus padded per-person crop inference; "
            "person and tracker unchanged."
        ),
        ppe_crop=True,
    ),
    "clahe": ExperimentConfig(
        name="clahe",
        description="CLAHE contrast enhancement before both detectors.",
        clahe=True,
    ),
    "botsort": ExperimentConfig(
        name="botsort",
        description="BoT-SORT tracker; detector settings unchanged.",
        tracker="botsort.yaml",
    ),
    "ppe_crop_clahe": ExperimentConfig(
        name="ppe_crop_clahe",
        description=(
            "Diagnostic combination only: per-person PPE crops plus CLAHE. "
            "Not a single-factor recommendation candidate."
        ),
        ppe_crop=True,
        clahe=True,
    ),
}


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "w", encoding="utf-8")

    def write(self, message: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat()}] {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    area_first = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    area_second = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    union = area_first + area_second - intersection
    return intersection / union if union > 0.0 else 0.0


def tile_windows(
    width: int,
    height: int,
    grid: int = 2,
    overlap: float = 0.10,
) -> list[tuple[int, int, int, int, str]]:
    if width <= 0 or height <= 0:
        return []
    tile_w = min(
        width,
        max(1, int(math.ceil(width / grid * (1.0 + overlap)))),
    )
    tile_h = min(
        height,
        max(1, int(math.ceil(height / grid * (1.0 + overlap)))),
    )
    x_starts = _starts(width, tile_w, grid)
    y_starts = _starts(height, tile_h, grid)
    windows = []
    for row, y in enumerate(y_starts):
        for col, x in enumerate(x_starts):
            windows.append((x, y, x + tile_w, y + tile_h, f"tile_{row}_{col}"))
    return windows


def _starts(length: int, tile: int, grid: int) -> list[int]:
    if tile >= length or grid <= 1:
        return [0]
    return sorted(
        {
            int(round(index * (length - tile) / (grid - 1)))
            for index in range(grid)
        }
    )


def greedy_nms(
    detections: list[Detection],
    iou_threshold: float = 0.50,
) -> list[Detection]:
    ordered = sorted(detections, key=lambda item: -item.confidence)
    kept: list[Detection] = []
    for detection in ordered:
        if all(
            box_iou(
                [detection.x1, detection.y1, detection.x2, detection.y2],
                [other.x1, other.y1, other.x2, other.y2],
            )
            < iou_threshold
            for other in kept
        ):
            kept.append(detection)
    return kept


def nms_per_ppe_class(
    detections: list[Detection],
    iou_threshold: float,
) -> list[Detection]:
    by_class: dict[str, list[Detection]] = defaultdict(list)
    for detection in detections:
        by_class[detection.class_name].append(detection)
    kept: list[Detection] = []
    for class_name in sorted(by_class):
        kept.extend(greedy_nms(by_class[class_name], iou_threshold))
    return kept


def clamp_box(
    box: list[float],
    width: int,
    height: int,
) -> list[float]:
    return [
        max(0.0, min(float(width), float(box[0]))),
        max(0.0, min(float(height), float(box[1]))),
        max(0.0, min(float(width), float(box[2]))),
        max(0.0, min(float(height), float(box[3]))),
    ]


def boxes_from_detections(
    detections: list[Detection],
    shape: tuple[int, int],
) -> Boxes:
    data = [
        [item.x1, item.y1, item.x2, item.y2, item.confidence, 0.0]
        for item in detections
    ]
    tensor = torch.tensor(data, dtype=torch.float32)
    if tensor.numel() == 0:
        tensor = torch.zeros((0, 6), dtype=torch.float32)
    return Boxes(tensor, orig_shape=shape)


def extract_boxes(
    result,
    detector: str,
    class_names: dict[int, str],
    *,
    with_track_id: bool = False,
    width: int,
    height: int,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    confidences = boxes.conf.detach().cpu().numpy()
    track_ids: list[int | None] = [None] * len(confidences)
    if with_track_id:
        id_tensor = getattr(boxes, "id", None)
        if id_tensor is not None:
            ids = id_tensor.detach().cpu().numpy().astype(int).tolist()
            if len(ids) == len(confidences):
                track_ids = [int(value) for value in ids]
    detections: list[Detection] = []
    for coordinates, class_id, confidence, track_id in zip(
        xyxy, classes, confidences, track_ids
    ):
        class_id = int(class_id)
        if class_id not in class_names:
            continue
        mapped = clamp_box(
            [
                float(coordinates[0]) + offset_x,
                float(coordinates[1]) + offset_y,
                float(coordinates[2]) + offset_x,
                float(coordinates[3]) + offset_y,
            ],
            width,
            height,
        )
        if mapped[2] <= mapped[0] or mapped[3] <= mapped[1]:
            continue
        detections.append(
            Detection(
                detector=detector,
                class_id=class_id,
                class_name=class_names[class_id],
                confidence=float(confidence),
                x1=mapped[0],
                y1=mapped[1],
                x2=mapped[2],
                y2=mapped[3],
                track_id=track_id,
            )
        )
    return detections


class ExperimentDetector:
    """Experiment-only detector with optional tiling, crops, and CLAHE."""

    def __init__(self, experiment: ExperimentConfig):
        self.experiment = experiment
        self.device = resolve_device(experiment.device)
        self.person_model = _load_detector(
            DEFAULT_PERSON_MODEL,
            "person",
        )
        self.ppe_model = _load_detector(DEFAULT_PPE_MODEL, "PPE")
        self._validate_class_maps()
        self._clahe = (
            cv2.createCLAHE(
                clipLimit=float(experiment.clahe_clip),
                tileGridSize=(
                    int(experiment.clahe_grid),
                    int(experiment.clahe_grid),
                ),
            )
            if experiment.clahe
            else None
        )
        self._tile_tracker = (
            self._make_bytetracker(experiment.tracker)
            if experiment.tiled_person
            else None
        )

    def _validate_class_maps(self) -> None:
        person_names = {
            int(key): str(value)
            for key, value in self.person_model.names.items()
        }
        if (
            COCO_PERSON_CLASS_ID not in person_names
            or person_names[COCO_PERSON_CLASS_ID].lower() != "person"
        ):
            raise ModelLoadError(
                "The person model must expose COCO class 0 as 'person'. "
                f"Found mapping: {person_names}"
            )
        ppe_names = {
            int(key): str(value).lower()
            for key, value in self.ppe_model.names.items()
        }
        expected = {key: value.lower() for key, value in PPE_CLASS_NAMES.items()}
        if ppe_names != expected:
            raise ModelLoadError(
                f"PPE model class mapping mismatch. Expected {expected}, "
                f"found {ppe_names}."
            )

    def _make_bytetracker(self, tracker_yaml: str) -> BYTETracker:
        config = IterableSimpleNamespace(
            **YAML.load(check_yaml(tracker_yaml))
        )
        config.device = self.device
        return BYTETracker(args=config)

    def reset_tracker(self) -> None:
        if self._tile_tracker is not None:
            self._tile_tracker = self._make_bytetracker(
                self.experiment.tracker
            )
        predictor = getattr(self.person_model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

    def _prepare_frame(self, frame):
        if self._clahe is None:
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        enhanced = self._clahe.apply(lightness)
        return cv2.cvtColor(
            cv2.merge((enhanced, channel_a, channel_b)),
            cv2.COLOR_LAB2BGR,
        )

    def _predict_person_standard(self, frame, tracking: bool):
        args = {
            "source": frame,
            "classes": [COCO_PERSON_CLASS_ID],
            "conf": self.experiment.person_conf,
            "iou": self.experiment.person_iou,
            "imgsz": self.experiment.person_imgsz,
            "device": self.device,
            "verbose": False,
        }
        if tracking:
            results = self.person_model.track(
                persist=True,
                tracker=self.experiment.tracker,
                **args,
            )
        else:
            results = self.person_model.predict(**args)
        if not results:
            raise RuntimeError("Person detector returned no result.")
        height, width = frame.shape[:2]
        return extract_boxes(
            results[0],
            "person_coco",
            {COCO_PERSON_CLASS_ID: "person"},
            with_track_id=tracking,
            width=width,
            height=height,
        )

    def _predict_person_tiled(self, frame, tracking: bool):
        height, width = frame.shape[:2]
        raw: list[Detection] = []
        for x1, y1, x2, y2, _source in tile_windows(
            width,
            height,
            grid=self.experiment.tile_grid,
            overlap=self.experiment.tile_overlap,
        ):
            tile = frame[y1:y2, x1:x2]
            if tile.size == 0:
                continue
            results = self.person_model.predict(
                source=tile,
                classes=[COCO_PERSON_CLASS_ID],
                conf=self.experiment.person_conf,
                iou=self.experiment.person_iou,
                imgsz=self.experiment.person_imgsz,
                device=self.device,
                max_det=self.experiment.max_det,
                verbose=False,
            )
            if not results:
                continue
            raw.extend(
                extract_boxes(
                    results[0],
                    "person_coco",
                    {COCO_PERSON_CLASS_ID: "person"},
                    width=width,
                    height=height,
                    offset_x=float(x1),
                    offset_y=float(y1),
                )
            )
        merged = greedy_nms(
            raw,
            iou_threshold=self.experiment.tile_global_nms_iou,
        )
        if not tracking:
            return merged
        if self._tile_tracker is None:
            raise RuntimeError("Tiled person tracking requires a tracker.")
        tracked = self._tile_tracker.update(
            boxes_from_detections(merged, (height, width)),
            img=frame,
        )
        if tracked is None or len(tracked) == 0:
            return []
        detections: list[Detection] = []
        for row in tracked:
            index = int(row[7])
            if index < 0 or index >= len(merged):
                continue
            source = merged[index]
            detections.append(
                Detection(
                    detector=source.detector,
                    class_id=source.class_id,
                    class_name=source.class_name,
                    confidence=source.confidence,
                    x1=source.x1,
                    y1=source.y1,
                    x2=source.x2,
                    y2=source.y2,
                    track_id=int(row[4]),
                )
            )
        return detections

    def _predict_ppe_full(self, frame):
        height, width = frame.shape[:2]
        results = self.ppe_model.predict(
            source=frame,
            classes=list(PPE_CLASS_NAMES),
            conf=self.experiment.ppe_conf,
            iou=self.experiment.ppe_iou,
            imgsz=self.experiment.ppe_imgsz,
            device=self.device,
            max_det=self.experiment.max_det,
            verbose=False,
        )
        if not results:
            return []
        return extract_boxes(
            results[0],
            "ppe_custom",
            {key: value for key, value in PPE_CLASS_NAMES.items()},
            width=width,
            height=height,
        )

    def _predict_ppe_crops(self, frame, persons: list[Detection]):
        if not persons:
            return []
        height, width = frame.shape[:2]
        crops = []
        placements = []
        for person in persons[: self.experiment.ppe_crop_max_persons]:
            box_width = max(1.0, person.x2 - person.x1)
            box_height = max(1.0, person.y2 - person.y1)
            if box_height < self.experiment.ppe_crop_min_person_height:
                continue
            pad_x = box_width * self.experiment.ppe_crop_padding
            pad_y = box_height * self.experiment.ppe_crop_padding
            x1 = max(0, int(math.floor(person.x1 - pad_x)))
            y1 = max(0, int(math.floor(person.y1 - pad_y)))
            x2 = min(width, int(math.ceil(person.x2 + pad_x)))
            y2 = min(height, int(math.ceil(person.y2 + pad_y)))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(crop)
            placements.append((x1, y1, person))
        if not crops:
            return []
        results = self.ppe_model.predict(
            source=crops,
            classes=list(PPE_CLASS_NAMES),
            conf=self.experiment.ppe_conf,
            iou=self.experiment.ppe_iou,
            imgsz=self.experiment.ppe_imgsz,
            device=self.device,
            max_det=self.experiment.max_det,
            batch=min(8, len(crops)),
            verbose=False,
        )
        detections: list[Detection] = []
        for result, (offset_x, offset_y, person) in zip(results, placements):
            candidates = extract_boxes(
                result,
                "ppe_custom",
                {key: value for key, value in PPE_CLASS_NAMES.items()},
                width=width,
                height=height,
                offset_x=float(offset_x),
                offset_y=float(offset_y),
            )
            margin_x = (person.x2 - person.x1) * 0.05
            margin_y = (person.y2 - person.y1) * 0.05
            for candidate in candidates:
                center_x = (candidate.x1 + candidate.x2) / 2.0
                center_y = (candidate.y1 + candidate.y2) / 2.0
                if not (
                    person.x1 - margin_x
                    <= center_x
                    <= person.x2 + margin_x
                    and person.y1 - margin_y
                    <= center_y
                    <= person.y2 + margin_y
                ):
                    continue
                detections.append(candidate)
        return detections

    def _predict_ppe(self, frame, persons: list[Detection]):
        detections = (
            self._predict_ppe_full(frame)
            if self.experiment.ppe_crop_include_full
            or not self.experiment.ppe_crop
            else []
        )
        if self.experiment.ppe_crop:
            detections.extend(self._predict_ppe_crops(frame, persons))
        if self.experiment.ppe_crop and len(detections) > 1:
            detections = nms_per_ppe_class(
                detections,
                iou_threshold=self.experiment.ppe_crop_nms_iou,
            )
        return detections

    def _detect(self, frame, tracking: bool):
        prepared = self._prepare_frame(frame)
        if self.experiment.tiled_person:
            persons = self._predict_person_tiled(prepared, tracking)
        else:
            persons = self._predict_person_standard(prepared, tracking)
        ppe = self._predict_ppe(prepared, persons)
        height, width = prepared.shape[:2]
        return ImageDetectionResult(
            image_path=Path("<video-frame>"),
            width=int(width),
            height=int(height),
            detections=[*persons, *ppe],
        )

    def detect_frame(self, frame, image_path="<video-frame>"):
        return self._detect(frame, tracking=False)

    def detect_tracked_frame(
        self,
        frame,
        image_path="<video-frame>",
        tracker="bytetrack.yaml",
        persist=True,
    ):
        return self._detect(frame, tracking=True)


def make_detection_config(experiment: ExperimentConfig) -> DetectionConfig:
    return DetectionConfig(
        person_model=DEFAULT_PERSON_MODEL,
        ppe_model=DEFAULT_PPE_MODEL,
        person_conf=experiment.person_conf,
        ppe_conf=experiment.ppe_conf,
        person_iou=experiment.person_iou,
        ppe_iou=experiment.ppe_iou,
        imgsz=640,
        device=experiment.device,
        batch_size=8,
    )


def make_video_config(args: argparse.Namespace) -> VideoConfig:
    return VideoConfig(
        tracker="bytetrack.yaml",
        frame_skip=1,
        max_processed_frames=max(0, args.max_frames),
        resize_width=0,
        save_annotated=bool(args.save_annotated),
        save_frames_json=True,
    )


def make_association_config(experiment: ExperimentConfig) -> AssociationConfig:
    return AssociationConfig(accept_score=experiment.association_accept)


def make_violation_config(experiment: ExperimentConfig) -> ViolationConfig:
    return ViolationConfig(
        min_person_confidence=experiment.person_conf,
        min_association_score=experiment.association_accept,
        min_ppe_evidence_confidence=PPE_EVIDENCE_CONF,
    )


def make_temporal_config() -> TemporalConfig:
    return TemporalConfig(
        history_window_frames=TEMPORAL_HISTORY,
        reset_after_lost_frames=TEMPORAL_RESET_AFTER_LOST,
        min_potential_observations=TEMPORAL_MIN_OBSERVATIONS,
        min_potential_ratio=TEMPORAL_MIN_RATIO,
        clear_confirm_frames=TEMPORAL_CLEAR_CONFIRM,
    )


def summarize_result(
    result,
    manifest: dict,
    experiment: ExperimentConfig,
) -> dict:
    summary = analyze_result(result, manifest)
    summary["experiment"] = experiment.name
    summary["experiment_description"] = experiment.description
    summary["content_type"] = CONTENT_TYPES.get(
        str(manifest.get("file", "")),
        summary.get("content_type", "unreviewed"),
    )

    frames_with_person = 0
    frames_with_ppe = 0
    frames_with_workers = 0
    person_heights: list[float] = []
    persons_with_track = 0
    for frame in result.frames:
        if frame.persons:
            frames_with_person += 1
        if frame.ppe_detections:
            frames_with_ppe += 1
        if frame.workers:
            frames_with_workers += 1
        for person in frame.persons:
            bbox = person.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            person_heights.append(max(0.0, float(bbox[3]) - float(bbox[1])))
            if person.get("track_id") is not None:
                persons_with_track += 1

    detections = summary.setdefault("detections", {})
    detections["frames_with_person"] = frames_with_person
    detections["frames_with_ppe"] = frames_with_ppe
    detections["frames_with_workers"] = frames_with_workers
    detections["persons_with_track"] = persons_with_track
    detections["person_under_32_px"] = sum(
        1 for value in person_heights if value < 32.0
    )
    detections["person_32_to_96_px"] = sum(
        1 for value in person_heights if 32.0 <= value < 96.0
    )
    detections["person_over_96_px"] = sum(
        1 for value in person_heights if value >= 96.0
    )
    detections["person_height_median_px"] = (
        round(float(statistics.median(person_heights)), 6)
        if person_heights
        else 0.0
    )
    summary["experiment_config"] = experiment.to_dict()
    return summary


def flatten_result(summary: dict) -> dict:
    row = flatten_summary(summary)
    detections = summary["detections"]
    observations = summary["worker_observations"]
    tracking = summary["tracking"]
    alerts = summary["alerts"]
    processing = summary["processing"]
    duration = max(0.0, float(summary["source"]["duration_seconds"]))
    row.update(
        {
            "experiment": summary["experiment"],
            "frames_with_person": detections.get("frames_with_person", 0),
            "frames_with_ppe": detections.get("frames_with_ppe", 0),
            "frames_with_workers": detections.get("frames_with_workers", 0),
            "persons_with_track": detections.get("persons_with_track", 0),
            "person_under_32_px": detections.get("person_under_32_px", 0),
            "person_32_to_96_px": detections.get("person_32_to_96_px", 0),
            "person_over_96_px": detections.get("person_over_96_px", 0),
            "person_height_median_px": detections.get(
                "person_height_median_px", 0.0
            ),
            "duplicate_persons": detections.get(
                "duplicate_persons_suppressed", 0
            ),
            "ppe_assigned": detections.get("ppe_assigned", 0),
            "ppe_unassigned": detections.get("ppe_unassigned", 0),
            "tracks": tracking.get("tracks", 0),
            "max_concurrent_workers": tracking.get(
                "max_concurrent_workers", 0
            ),
            "id_switch_events": tracking.get("id_switch_events", 0),
            "alerts": alerts.get("count", 0),
            "alerts_active_at_video_end": alerts.get(
                "alerts_active_at_video_end", 0
            ),
            "alerts_per_minute": round(
                alerts.get("count", 0) / (duration / 60.0),
                6,
            )
            if duration > 0.0
            else 0.0,
            "potential_observation_fraction": round(
                observations.get("potential_observations", 0)
                / observations.get("workers_total", 1),
                6,
            )
            if observations.get("workers_total", 0)
            else 0.0,
            "offline_wall_seconds": processing.get(
                "processing_wall_seconds", 0.0
            ),
        }
    )
    return row


def aggregate_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["experiment"])].append(row)
    aggregates = []
    for experiment, items in grouped.items():
        processed = sum(int(item["processed_frames"]) for item in items)
        wall = sum(float(item["offline_wall_seconds"] or 0.0) for item in items)
        duration = sum(float(item["duration_seconds"] or 0.0) for item in items)
        alerts = sum(int(item["alerts"]) for item in items)
        workers = sum(int(item["worker_observations"]) for item in items)
        potential = sum(int(item["potential_observations"]) for item in items)
        persistent = sum(int(item["persistent_observations"]) for item in items)
        row = {
            "experiment": experiment,
            "videos": len(items),
            "source_frames": sum(int(item["source_frames"]) for item in items),
            "processed_frames": processed,
            "processing_fps": round(processed / wall, 6) if wall > 0 else 0.0,
            "average_frame_ms": round(1000.0 * wall / processed, 6)
            if processed
            else 0.0,
            "duration_seconds": round(duration, 6),
            "tracks": sum(int(item["tracks"]) for item in items),
            "max_concurrent_workers": max(
                int(item["max_concurrent_workers"]) for item in items
            ),
            "id_switch_events": sum(
                int(item["id_switch_events"]) for item in items
            ),
            "person_detections": sum(
                int(item["person_detections"]) for item in items
            ),
            "persons_with_track": sum(
                int(item["persons_with_track"]) for item in items
            ),
            "person_under_32_px": sum(
                int(item["person_under_32_px"]) for item in items
            ),
            "person_32_to_96_px": sum(
                int(item["person_32_to_96_px"]) for item in items
            ),
            "duplicate_persons": sum(
                int(item["duplicate_persons"]) for item in items
            ),
            "helmet_detections": sum(
                int(item["helmet_detections"]) for item in items
            ),
            "head_detections": sum(
                int(item["head_detections"]) for item in items
            ),
            "vest_detections": sum(
                int(item["vest_detections"]) for item in items
            ),
            "ppe_assigned": sum(int(item["ppe_assigned"]) for item in items),
            "ppe_unassigned": sum(
                int(item["ppe_unassigned"]) for item in items
            ),
            "worker_observations": workers,
            "frames_with_person": sum(
                int(item["frames_with_person"]) for item in items
            ),
            "frames_with_workers": sum(
                int(item["frames_with_workers"]) for item in items
            ),
            "compliant_observations": sum(
                int(item["compliant_observations"]) for item in items
            ),
            "uncertain_observations": sum(
                int(item["uncertain_observations"]) for item in items
            ),
            "potential_observations": potential,
            "persistent_observations": persistent,
            "alerts": alerts,
            "alerts_per_minute": round(alerts / (duration / 60.0), 6)
            if duration > 0
            else 0.0,
            "errors": sum(int(item["errors"]) for item in items),
        }
        aggregates.append(row)
    order = {name: index for index, name in enumerate(EXPERIMENTS)}
    return sorted(aggregates, key=lambda item: order.get(item["experiment"], 999))


def add_baseline_deltas(rows: list[dict]) -> None:
    baseline = {
        str(row["video"]): row
        for row in rows
        if row["experiment"] == "baseline"
    }
    fields = (
        "person_detections",
        "persons_with_track",
        "person_under_32_px",
        "person_32_to_96_px",
        "helmet_detections",
        "head_detections",
        "vest_detections",
        "worker_observations",
        "potential_observations",
        "persistent_observations",
        "alerts",
        "tracks",
        "id_switch_events",
        "processing_fps",
    )
    for row in rows:
        reference = baseline.get(str(row["video"]))
        if reference is None:
            continue
        for field in fields:
            left = row.get(field)
            right = reference.get(field)
            if left is None or right is None:
                continue
            row[f"delta_{field}"] = round(float(left) - float(right), 6)


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                "" if value is None else str(value).replace("|", "/")
                for value in row
            )
            + " |"
        )
    return "\n".join(lines)


def write_plan(path: Path) -> None:
    text = """# Phase 9 Experiment Plan

## Scope

Phase 9 tests detection and tracking robustness on the same four videos used in
Phase 8. The baseline pipeline, original checkpoints, datasets, and Phase 1-8
outputs remain unchanged.

There is no manual ground truth for these videos. No precision, recall, F1,
mAP, accuracy, or IDF1 improvement is claimed. Counts are operational metrics;
extra detections are candidate detections, not confirmed true positives.

## Fixed baseline

- Person: `yolov8n.pt`, COCO class 0, confidence 0.35, IoU 0.70, imgsz 640.
- PPE: `runs/site_sentinel/yolov8n_ppe/weights/best.pt`, confidence 0.25.
- Tracker: ByteTrack defaults.
- Association accept score: 0.58.
- Temporal window: 15 frames, 30-frame reset, 3 observations, 0.60 ratio.
- Videos: `vid1.mp4`, `vid2.mp4`, `vid3.mp4`, `vid 4.mp4`.

## Experiment matrix

| Experiment | Single factor | Purpose |
|---|---|---|
| `baseline` | none | Reproduce Phase 8 reference behavior. |
| `person960` | person imgsz 960 | Test moderate person-resolution increase. |
| `person1280` | person imgsz 1280 | Test high person-resolution increase. |
| `tile640` | 2x2 person tiles | Test candidate recovery for distant workers. |
| `ppe960` | PPE imgsz 960 | Test PPE evidence at higher resolution. |
| `ppe_crop` | per-person PPE crops | Test PPE evidence on small workers. |
| `clahe` | contrast enhancement | Test low-light and low-contrast visibility. |
| `botsort` | tracker | Test track continuity without detector changes. |
| `ppe_crop_clahe` | diagnostic combination | Check interaction only; not a single-factor winner. |

## Metrics

- Processing fps and average frame time.
- Person detections, frames with people, and person-height buckets.
- PPE detections by class and assigned/unassigned counts.
- Worker observations, compliant/uncertain/potential/persistent observations.
- Unique tracks, maximum concurrent workers, and ID-switch events.
- Alerts, alerts per minute, and alerts active at video end.
- Duplicate person suppression.
- Errors and failures.

## Decision rules

- Prefer improvements that increase distant-worker evidence and PPE association
  without a large increase in duplicate detections or unstable track IDs.
- Treat additional alerts as candidates requiring visual review, not as proven
  recovered violations.
- Reject configurations whose latency or memory cost is impractical.
- Keep failed experiments and document them.
- Do not tune on the Phase 7 PPE test split.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_reports(
    output_dir: Path,
    summaries: list[dict],
    rows: list[dict],
    best_experiment: str | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summaries)
    write_csv(output_dir / "summary.csv", rows)
    aggregates = aggregate_rows(rows)
    write_csv(output_dir / "aggregate.csv", aggregates)

    aggregate_headers = [
        "Experiment",
        "Frames",
        "FPS",
        "Tracks",
        "Person dets",
        "Small <32",
        "Small 32-96",
        "PPE assigned",
        "Workers",
        "Potential",
        "Persistent",
        "Alerts",
        "ID switches",
    ]
    aggregate_table = md_table(
        aggregate_headers,
        [
            [
                item["experiment"],
                item["processed_frames"],
                f"{item['processing_fps']:.2f}",
                item["tracks"],
                item["person_detections"],
                item["person_under_32_px"],
                item["person_32_to_96_px"],
                item["ppe_assigned"],
                item["worker_observations"],
                item["potential_observations"],
                item["persistent_observations"],
                item["alerts"],
                item["id_switch_events"],
            ]
            for item in aggregates
        ],
    )

    delta_headers = [
        "Experiment",
        "Video",
        "Δ person dets",
        "Δ small <32",
        "Δ small 32-96",
        "Δ workers",
        "Δ potential",
        "Δ persistent",
        "Δ alerts",
        "Δ ID switches",
        "Δ fps",
    ]
    delta_rows = []
    for row in rows:
        if row["experiment"] == "baseline":
            continue
        delta_rows.append(
            [
                row["experiment"],
                row["video"],
                row.get("delta_person_detections"),
                row.get("delta_person_under_32_px"),
                row.get("delta_person_32_to_96_px"),
                row.get("delta_worker_observations"),
                row.get("delta_potential_observations"),
                row.get("delta_persistent_observations"),
                row.get("delta_alerts"),
                row.get("delta_id_switch_events"),
                (
                    f"{row.get('delta_processing_fps'):+.2f}"
                    if row.get("delta_processing_fps") is not None
                    else None
                ),
            ]
        )

    per_video_headers = [
        "Experiment",
        "Video",
        "Frames",
        "FPS",
        "Tracks",
        "Person dets",
        "Workers",
        "Potential",
        "Persistent",
        "Alerts",
        "ID switches",
    ]
    per_video_table = md_table(
        per_video_headers,
        [
            [
                row["experiment"],
                row["video"],
                row["processed_frames"],
                f"{row['processing_fps']:.2f}",
                row["tracks"],
                row["person_detections"],
                row["worker_observations"],
                row["potential_observations"],
                row["persistent_observations"],
                row["alerts"],
                row["id_switch_events"],
            ]
            for row in rows
        ],
    )

    lines = [
        "# Phase 9 Robustness Results",
        "",
        f"Created: {datetime.now(timezone.utc).isoformat()}",
        "",
        "No manual ground truth exists for these videos. All values are "
        "operational or label-independent. Extra detections are candidate "
        "detections, not confirmed true positives.",
        "",
        "## Aggregate results",
        "",
        aggregate_table,
        "",
        "## Per-video results",
        "",
        per_video_table,
        "",
        "## Deltas versus baseline",
        "",
        md_table(delta_headers, delta_rows) if delta_rows else "No non-baseline runs.",
        "",
        "## Interpretation guardrails",
        "",
        "- Increased person counts may reflect recovered distant workers or more "
        "false positives; visual review is required.",
        "- Increased PPE associations may reduce UNCERTAIN observations, but "
        "without labels this is not measured accuracy.",
        "- Alert changes are candidate changes, not confirmed violation accuracy.",
        "- Tiled and crop modes have additional latency and duplicate risk.",
        "- `ppe_crop_clahe` is a diagnostic combination and is not a "
        "single-factor winner.",
        "- Performance is load-sensitive. One `ppe_crop_clahe` `vid 4.mp4` "
        "run was heavily degraded by machine load; use only same-run relative "
        "timings, not absolute cross-run comparisons.",
        "",
    ]
    (output_dir / "EXPERIMENT_RESULTS.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    config_headers = [
        "Experiment",
        "Person imgsz",
        "PPE imgsz",
        "Tiled",
        "PPE crop",
        "CLAHE",
        "Tracker",
        "Description",
    ]
    config_table = md_table(
        config_headers,
        [
            [
                config.name,
                config.person_imgsz,
                config.ppe_imgsz,
                config.tiled_person,
                config.ppe_crop,
                config.clahe,
                config.tracker,
                config.description,
            ]
            for config in EXPERIMENTS.values()
            if any(row["experiment"] == config.name for row in rows)
        ],
    )
    config_lines = [
        "# Configuration Comparison",
        "",
        config_table,
        "",
        "The baseline uses ByteTrack and the Phase 8 detector settings. "
        "Experiment-only behavior is implemented in "
        "`scripts/phase9_robustness.py`; production modules are unchanged.",
        "",
    ]
    (output_dir / "CONFIGURATION_COMPARISON.md").write_text(
        "\n".join(config_lines),
        encoding="utf-8",
    )

    if best_experiment:
        baseline = {
            row["video"]: row
            for row in rows
            if row["experiment"] == "baseline"
        }
        candidates = [
            row for row in rows if row["experiment"] == best_experiment
        ]
        comparison_rows = []
        for row in candidates:
            reference = baseline.get(row["video"])
            if reference is None:
                continue
            comparison_rows.append(
                [
                    row["video"],
                    reference["processing_fps"],
                    row["processing_fps"],
                    reference["person_detections"],
                    row["person_detections"],
                    reference["potential_observations"],
                    row["potential_observations"],
                    reference["alerts"],
                    row["alerts"],
                    reference["id_switch_events"],
                    row["id_switch_events"],
                ]
            )
        best_lines = [
            "# Baseline vs Selected Candidate",
            "",
            f"Selected candidate: `{best_experiment}`",
            "",
            "This is a review candidate selected from label-independent metrics. "
            "It is not claimed to be more accurate without ground truth.",
            "",
            md_table(
                [
                    "Video",
                    "Baseline FPS",
                    "Candidate FPS",
                    "Baseline persons",
                    "Candidate persons",
                    "Baseline potential",
                    "Candidate potential",
                    "Baseline alerts",
                    "Candidate alerts",
                    "Baseline ID switches",
                    "Candidate ID switches",
                ],
                comparison_rows,
            ),
            "",
            "See `EXPERIMENT_RESULTS.md` for all experiments and deltas.",
            "",
        ]
        (output_dir / "BASELINE_VS_BEST.md").write_text(
            "\n".join(best_lines),
            encoding="utf-8",
        )

    failure_lines = [
        "# Phase 9 Failure Cases and Review Targets",
        "",
        "Generated from operational metrics only; no ground-truth failure claims.",
        "",
        "## Known review targets from Phase 8",
        "",
        "- `vid2.mp4`: severe distance-related candidate loss; very small people.",
        "- `vid3.mp4`: structural-steel scene with ID-switch risk.",
        "- `vid4.mp4` (`vid 4.mp4`): night concrete scene with many ID switches.",
        "- Frame-level potential evidence can be noisy; persistent alerts are the "
        "more conservative signal.",
        "",
        "## Automatic indicators by experiment",
        "",
    ]
    for item in aggregates:
        failure_lines.append(
            f"- `{item['experiment']}`: {item['alerts']} alerts, "
            f"{item['id_switch_events']} ID switches, "
            f"{item['uncertain_observations']} uncertain observations, "
            f"{item['duplicate_persons']} duplicate persons suppressed."
        )
    failure_lines.extend(
        [
            "",
            "Visual comparison sheets and manually reviewed examples are "
            "required before treating any candidate as a recovered detection.",
            "",
        ]
    )
    (output_dir / "FAILURE_CASES.md").write_text(
        "\n".join(failure_lines),
        encoding="utf-8",
    )


def parse_experiments(value: str) -> list[ExperimentConfig]:
    if value.strip().lower() == "all":
        return list(EXPERIMENTS.values())
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [name for name in names if name not in EXPERIMENTS]
    if unknown:
        raise ValueError(
            f"Unknown experiments: {', '.join(unknown)}. "
            f"Available: {', '.join(EXPERIMENTS)}"
        )
    return [EXPERIMENTS[name] for name in names]


def select_videos(
    videos: list[Path],
    selection: str,
) -> list[Path]:
    if not selection.strip():
        return videos
    wanted = {
        safe_stem(Path(item.strip()))
        for item in selection.split(",")
        if item.strip()
    }
    selected = [video for video in videos if safe_stem(video) in wanted]
    missing = wanted - {safe_stem(video) for video in selected}
    if missing:
        raise ValueError(f"Unknown videos: {', '.join(sorted(missing))}")
    return selected


def load_existing_summaries(output_dir: Path) -> list[dict]:
    path = output_dir / "summary.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_plan(output_dir / "EXPERIMENT_PLAN.md")

    if args.plan_only:
        print(f"Wrote {output_dir / 'EXPERIMENT_PLAN.md'}")
        return 0

    experiments = parse_experiments(args.experiments)
    videos = select_videos(find_videos(args.video_dir), args.videos)
    if not videos:
        print("No supported videos found.", file=sys.stderr)
        return 2

    logger = Logger(output_dir / "logs" / "phase9_experiments.log")
    try:
        logger.write(
            f"Phase 9 experiments: "
            f"{', '.join(item.name for item in experiments)}"
        )
        logger.write(f"Videos: {', '.join(video.name for video in videos)}")
        manifests = {
            str(video): inspect_video(video)
            for video in videos
        }
        write_json(output_dir / "video_manifest.json", manifests)

        summaries = load_existing_summaries(output_dir)
        rows = [flatten_result(summary) for summary in summaries]
        summary_index = {
            (str(summary.get("experiment")), str(summary.get("file"))): summary
            for summary in summaries
        }

        video_config = make_video_config(args)
        association_config = make_association_config(experiments[0])
        violation_config = make_violation_config(experiments[0])
        temporal_config = make_temporal_config()
        for experiment in experiments:
            experiment_dir = output_dir / "experiments" / experiment.name
            experiment_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                experiment_dir / "experiment_config.json",
                experiment.to_dict(),
            )
            logger.write(
                f"Loading detector for {experiment.name}: "
                f"person_imgsz={experiment.person_imgsz}, "
                f"ppe_imgsz={experiment.ppe_imgsz}, "
                f"tiled={experiment.tiled_person}, "
                f"ppe_crop={experiment.ppe_crop}, "
                f"clahe={experiment.clahe}, "
                f"tracker={experiment.tracker}"
            )
            load_started = time.perf_counter()
            detector = ExperimentDetector(experiment)
            load_seconds = time.perf_counter() - load_started
            logger.write(
                f"Detector loaded in {load_seconds:.3f}s on {detector.device}"
            )

            if args.warmup_seconds > 0:
                warmup_started = time.perf_counter()
                warmup_frame = np.full((640, 640, 3), 114, dtype=np.uint8)
                warmup_count = 0
                while (
                    warmup_count < 2
                    or time.perf_counter() - warmup_started
                    < args.warmup_seconds
                ):
                    detector.detect_frame(warmup_frame)
                    warmup_count += 1
                detector.reset_tracker()
                logger.write(
                    f"Warmup {experiment.name}: {warmup_count} frames in "
                    f"{time.perf_counter() - warmup_started:.3f}s"
                )

            association_config = make_association_config(experiment)
            violation_config = make_violation_config(experiment)
            for video in videos:
                key = (experiment.name, video.name)
                if args.skip_existing and key in summary_index:
                    logger.write(f"Skipping existing {experiment.name}: {video.name}")
                    continue
                logger.write(f"Processing {experiment.name}: {video.name}")
                try:
                    result = process_video(
                        video,
                        experiment_dir / "videos",
                        detection_config=make_detection_config(experiment),
                        association_config=association_config,
                        violation_config=violation_config,
                        temporal_config=temporal_config,
                        video_config=video_config,
                        detector=detector,
                        output_name=safe_stem(video),
                    )
                    summary = summarize_result(
                        result,
                        manifests[str(video)],
                        experiment,
                    )
                    summary_index[key] = summary
                    summary["experiment_config"] = experiment.to_dict()
                    summaries = [
                        item
                        for item in summaries
                        if not (
                            item.get("experiment") == experiment.name
                            and item.get("file") == summary.get("file")
                        )
                    ]
                    summaries.append(summary)
                    write_json(
                        experiment_dir / "reports" / f"{safe_stem(video)}.json",
                        summary,
                    )
                    logger.write(
                        f"Completed {experiment.name}: {video.name}: "
                        f"{result.processed_frames} frames, "
                        f"{result.performance.get('processing_fps', 0.0):.2f} fps, "
                        f"{len(result.track_summaries)} tracks, "
                        f"{len(result.alerts)} alerts"
                    )
                except Exception as error:
                    logger.write(
                        f"FAILED {experiment.name}: {video.name}: "
                        f"{type(error).__name__}: {error}"
                    )
                    logger.write(traceback.format_exc())
                    continue

                rows = [flatten_result(item) for item in summaries]
                add_baseline_deltas(rows)
                write_reports(
                    output_dir,
                    summaries,
                    rows,
                    best_experiment=args.best_experiment,
                )

            detector = None

        summaries = load_existing_summaries(output_dir)
        rows = [flatten_result(summary) for summary in summaries]
        add_baseline_deltas(rows)
        write_reports(
            output_dir,
            summaries,
            rows,
            best_experiment=args.best_experiment,
        )
        logger.write("Phase 9 experiment run finished")
        return 0
    finally:
        logger.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 9 robustness experiments without manual labels."
        )
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=DEFAULT_VIDEO_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--experiments",
        default="baseline",
        help=(
            "Comma-separated experiment names or 'all'. Available: "
            + ", ".join(EXPERIMENTS)
        ),
    )
    parser.add_argument(
        "--videos",
        default="",
        help="Optional comma-separated video stems, e.g. vid1,vid2.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional per-video frame cap for smoke testing only.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        help="Write annotated.mp4 for each experiment/video (large).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
    )
    parser.add_argument(
        "--best-experiment",
        default=None,
        help="Optional experiment name for BASELINE_VS_BEST.md.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Regenerate reports from existing summary.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.report_only:
        output_dir = args.output_dir.resolve()
        summaries = load_existing_summaries(output_dir)
        if not summaries:
            print("No existing summary.json found.", file=sys.stderr)
            return 2
        rows = [flatten_result(summary) for summary in summaries]
        add_baseline_deltas(rows)
        write_reports(
            output_dir,
            summaries,
            rows,
            best_experiment=args.best_experiment,
        )
        print(f"Reports regenerated in {output_dir}")
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
