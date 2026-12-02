"""Experimental PPE-anchored recovery for workers missed by the person detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.detection import Detection


@dataclass(frozen=True)
class PartialRecoveryConfig:
    min_helmet_confidence: float = 0.50
    min_vest_confidence: float = 0.25
    max_center_offset_ratio: float = 0.60
    min_vertical_gap_ratio: float = -0.20
    max_vertical_gap_ratio: float = 1.50
    min_vest_helmet_width_ratio: float = 0.70
    max_vest_helmet_width_ratio: float = 3.00
    min_box_height_ratio: float = 0.04
    max_box_aspect_ratio: float = 1.20
    max_person_iou: float = 0.20
    max_person_containment: float = 0.60
    candidate_confidence_cap: float = 0.30
    horizontal_padding_ratio: float = 0.08
    top_padding_ratio: float = 0.10
    bottom_padding_ratio: float = 0.25
    max_candidates: int = 4

    def __post_init__(self) -> None:
        for name in (
            "min_helmet_confidence",
            "min_vest_confidence",
            "max_person_iou",
            "max_person_containment",
            "candidate_confidence_cap",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        for name in (
            "max_center_offset_ratio",
            "max_vertical_gap_ratio",
            "min_vest_helmet_width_ratio",
            "max_vest_helmet_width_ratio",
            "min_box_height_ratio",
            "max_box_aspect_ratio",
            "horizontal_padding_ratio",
            "top_padding_ratio",
            "bottom_padding_ratio",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if float(self.min_vertical_gap_ratio) < -1.0:
            raise ValueError("min_vertical_gap_ratio must be at least -1")
        if float(self.max_vest_helmet_width_ratio) < float(
            self.min_vest_helmet_width_ratio
        ):
            raise ValueError(
                "max_vest_helmet_width_ratio must be at least "
                "min_vest_helmet_width_ratio"
            )
        if int(self.max_candidates) <= 0:
            raise ValueError("max_candidates must be positive")


def _intersection_area(first: Detection, second: Detection) -> float:
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    return width * height


def _iou(first: Detection, second: Detection) -> float:
    intersection = _intersection_area(first, second)
    union = first.area + second.area - intersection
    return intersection / union if union > 0 else 0.0


def _containment(inner: Detection, outer: Detection) -> float:
    if inner.area <= 0:
        return 0.0
    return _intersection_area(inner, outer) / inner.area


def _pair_is_plausible(
    helmet: Detection,
    vest: Detection,
    config: PartialRecoveryConfig,
) -> bool:
    if helmet.class_name != "helmet" or vest.class_name != "vest":
        return False
    if helmet.confidence < config.min_helmet_confidence:
        return False
    if vest.confidence < config.min_vest_confidence:
        return False
    if helmet.height <= 0 or vest.height <= 0:
        return False

    helmet_center_x = (helmet.x1 + helmet.x2) / 2.0
    vest_center_x = (vest.x1 + vest.x2) / 2.0
    center_scale = max(helmet.width, vest.width, 1.0)
    center_offset = abs(helmet_center_x - vest_center_x) / center_scale
    if center_offset > config.max_center_offset_ratio:
        return False

    vertical_gap = (vest.y1 - helmet.y2) / helmet.height
    if not (
        config.min_vertical_gap_ratio
        <= vertical_gap
        <= config.max_vertical_gap_ratio
    ):
        return False

    width_ratio = vest.width / helmet.width if helmet.width > 0 else 0.0
    if not (
        config.min_vest_helmet_width_ratio
        <= width_ratio
        <= config.max_vest_helmet_width_ratio
    ):
        return False
    return True


def _candidate_from_pair(
    helmet: Detection,
    vest: Detection,
    width: int,
    height: int,
    config: PartialRecoveryConfig,
) -> Detection | None:
    x1 = min(helmet.x1, vest.x1)
    x2 = max(helmet.x2, vest.x2)
    y1 = min(helmet.y1, vest.y1)
    y2 = max(helmet.y2, vest.y2)

    pad_x = (x2 - x1) * config.horizontal_padding_ratio
    pad_top = helmet.height * config.top_padding_ratio
    pad_bottom = max(0.0, y2 - y1) * config.bottom_padding_ratio
    x1 = max(0.0, x1 - pad_x)
    x2 = min(float(width), x2 + pad_x)
    y1 = max(0.0, y1 - pad_top)
    y2 = min(float(height), y2 + pad_bottom)

    candidate = Detection(
        detector="person_coco",
        class_id=0,
        class_name="person",
        confidence=min(
            config.candidate_confidence_cap,
            (helmet.confidence + vest.confidence) / 2.0,
        ),
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        track_id=None,
        partial_candidate=True,
    )
    if candidate.area <= 0 or candidate.height <= 0:
        return None
    if candidate.height / float(height) < config.min_box_height_ratio:
        return None
    if candidate.width / candidate.height > config.max_box_aspect_ratio:
        return None
    return candidate


def recover_partial_workers(
    persons: Sequence[Detection],
    ppe_detections: Sequence[Detection],
    width: int,
    height: int,
    config: PartialRecoveryConfig | None = None,
) -> list[Detection]:
    """Return low-confidence person candidates anchored by helmet and vest pairs."""
    config = config or PartialRecoveryConfig()
    if width <= 0 or height <= 0:
        return []

    helmets = sorted(
        (
            detection
            for detection in ppe_detections
            if detection.class_name == "helmet"
            and detection.confidence >= config.min_helmet_confidence
        ),
        key=lambda detection: detection.confidence,
        reverse=True,
    )
    vests = [
        detection
        for detection in ppe_detections
        if detection.class_name == "vest"
        and detection.confidence >= config.min_vest_confidence
    ]
    if not helmets or not vests:
        return []

    candidates: list[Detection] = []
    used_vests: set[int] = set()
    for helmet in helmets:
        best_vest: Detection | None = None
        best_index = -1
        best_score = -1.0
        for index, vest in enumerate(vests):
            if index in used_vests:
                continue
            if not _pair_is_plausible(helmet, vest, config):
                continue
            score = helmet.confidence + vest.confidence
            if score > best_score:
                best_score = score
                best_vest = vest
                best_index = index
        if best_vest is None:
            continue
        candidate = _candidate_from_pair(
            helmet,
            best_vest,
            width,
            height,
            config,
        )
        if candidate is None:
            continue
        if any(_iou(candidate, person) > config.max_person_iou for person in persons):
            continue
        if any(
            _containment(candidate, person) > config.max_person_containment
            for person in persons
        ):
            continue
        if any(
            _iou(candidate, existing) > config.max_person_iou
            for existing in candidates
        ):
            continue
        candidates.append(candidate)
        used_vests.add(best_index)
        if len(candidates) >= config.max_candidates:
            break

    candidates.sort(key=lambda detection: detection.confidence, reverse=True)
    return candidates
