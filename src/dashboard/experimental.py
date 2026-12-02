"""Experimental PPE crop detector used only by the dashboard profile."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from src.detection import CombinedDetector, DetectionConfig
from src.detection.pipeline import (
    COCO_PERSON_CLASS_ID,
    PPE_CLASS_NAMES,
    Detection,
    ImageDetectionResult,
)


def _box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def greedy_nms(
    detections: list[Detection],
    iou_threshold: float,
) -> list[Detection]:
    ordered = sorted(detections, key=lambda item: -item.confidence)
    kept: list[Detection] = []
    for detection in ordered:
        if all(
            _box_iou(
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
    grouped: dict[str, list[Detection]] = defaultdict(list)
    for detection in detections:
        grouped[detection.class_name].append(detection)
    kept: list[Detection] = []
    for class_name in sorted(grouped):
        kept.extend(greedy_nms(grouped[class_name], iou_threshold))
    return kept


def _clamp_box(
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


class PPECropDetector(CombinedDetector):
    """Production detector plus padded per-person PPE crop inference."""

    def __init__(
        self,
        config: DetectionConfig | None = None,
        *,
        padding: float = 0.15,
        min_person_height: float = 16.0,
        include_full_frame: bool = True,
        nms_iou: float = 0.55,
        max_persons: int = 12,
    ):
        super().__init__(config)
        self.crop_padding = float(padding)
        self.crop_min_person_height = float(min_person_height)
        self.crop_include_full = bool(include_full_frame)
        self.crop_nms_iou = float(nms_iou)
        self.crop_max_persons = int(max_persons)

    def _predict_crops(
        self,
        frame,
        persons: list[Detection],
    ) -> list[Detection]:
        if not persons:
            return []
        height, width = frame.shape[:2]
        crops = []
        placements = []
        for person in persons[: self.crop_max_persons]:
            box_width = max(1.0, person.x2 - person.x1)
            box_height = max(1.0, person.y2 - person.y1)
            if box_height < self.crop_min_person_height:
                continue
            pad_x = box_width * self.crop_padding
            pad_y = box_height * self.crop_padding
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
            conf=self.config.ppe_conf,
            iou=self.config.ppe_iou,
            imgsz=self.config.ppe_imgsz,
            device=self.device,
            batch=min(8, len(crops)),
            verbose=False,
        )
        detections: list[Detection] = []
        for result, (offset_x, offset_y, person) in zip(results, placements):
            candidates = self._extract(
                result,
                "ppe_custom",
                {key: value for key, value in PPE_CLASS_NAMES.items()},
            )
            margin_x = (person.x2 - person.x1) * 0.05
            margin_y = (person.y2 - person.y1) * 0.05
            for candidate in candidates:
                mapped = _clamp_box(
                    [
                        candidate.x1 + offset_x,
                        candidate.y1 + offset_y,
                        candidate.x2 + offset_x,
                        candidate.y2 + offset_y,
                    ],
                    width,
                    height,
                )
                if mapped[2] <= mapped[0] or mapped[3] <= mapped[1]:
                    continue
                center_x = (mapped[0] + mapped[2]) / 2.0
                center_y = (mapped[1] + mapped[3]) / 2.0
                if not (
                    person.x1 - margin_x
                    <= center_x
                    <= person.x2 + margin_x
                    and person.y1 - margin_y
                    <= center_y
                    <= person.y2 + margin_y
                ):
                    continue
                detections.append(
                    Detection(
                        detector="ppe_custom",
                        class_id=candidate.class_id,
                        class_name=candidate.class_name,
                        confidence=candidate.confidence,
                        x1=mapped[0],
                        y1=mapped[1],
                        x2=mapped[2],
                        y2=mapped[3],
                    )
                )
        return detections

    def _detect_frame_internal(
        self,
        frame,
        image_path: Path | str,
        track_people: bool,
        tracker: str = "bytetrack.yaml",
        persist: bool = True,
    ) -> ImageDetectionResult:
        base = super()._detect_frame_internal(
            frame,
            image_path=image_path,
            track_people=track_people,
            tracker=tracker,
            persist=persist,
        )
        persons = [
            detection
            for detection in base.detections
            if detection.detector == "person_coco"
            and detection.class_id == COCO_PERSON_CLASS_ID
        ]
        full_ppe = [
            detection
            for detection in base.detections
            if detection.detector == "ppe_custom"
        ]
        crop_ppe = self._predict_crops(frame, persons)
        ppe = (
            [*full_ppe, *crop_ppe]
            if self.crop_include_full
            else crop_ppe
        )
        if len(ppe) > 1:
            ppe = nms_per_ppe_class(ppe, self.crop_nms_iou)
        return ImageDetectionResult(
            image_path=Path(image_path),
            width=base.width,
            height=base.height,
            detections=[*persons, *ppe],
        )
