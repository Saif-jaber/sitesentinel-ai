"""Experimental person-candidate recovery and pre-track duplicate suppression."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from src.detection import Detection


@dataclass(frozen=True)
class PersonRecoveryConfig:
    duplicate_iou: float = 0.55
    duplicate_containment: float = 0.80
    duplicate_max_area_ratio: float = 0.60
    duplicate_max_height_ratio: float = 0.70
    anchor_iou: float = 0.45
    anchor_containment: float = 0.70
    min_height_ratio: float = 0.045
    max_aspect_ratio: float = 1.20
    max_recovered: int = 30

    def __post_init__(self) -> None:
        for name in (
            "duplicate_iou",
            "duplicate_containment",
            "duplicate_max_area_ratio",
            "duplicate_max_height_ratio",
            "anchor_iou",
            "anchor_containment",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        for name in ("min_height_ratio", "max_aspect_ratio"):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if int(self.max_recovered) <= 0:
            raise ValueError("max_recovered must be positive")


def _intersection_area(first: Detection, second: Detection) -> float:
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    return width * height


def _iou(first: Detection, second: Detection) -> float:
    intersection = _intersection_area(first, second)
    union = first.area + second.area - intersection
    return intersection / union if union > 0.0 else 0.0


def _containment(inner: Detection, outer: Detection) -> float:
    if inner.area <= 0.0:
        return 0.0
    return _intersection_area(inner, outer) / inner.area


def _is_duplicate(
    candidate: Detection,
    existing: Detection,
    config: PersonRecoveryConfig,
) -> bool:
    if _iou(candidate, existing) >= config.duplicate_iou:
        return True
    smaller, larger = (
        (candidate, existing)
        if candidate.area <= existing.area
        else (existing, candidate)
    )
    if larger.area <= 0.0:
        return False
    containment = _containment(smaller, larger)
    if containment < config.duplicate_containment:
        return False
    area_ratio = smaller.area / larger.area
    height_ratio = smaller.height / larger.height if larger.height > 0 else 1.0
    return (
        area_ratio <= config.duplicate_max_area_ratio
        or height_ratio <= config.duplicate_max_height_ratio
    )


def _is_plausible(
    candidate: Detection,
    width: int,
    height: int,
    config: PersonRecoveryConfig,
) -> bool:
    if candidate.area <= 0.0 or candidate.height <= 0.0:
        return False
    if candidate.height / float(height) < config.min_height_ratio:
        return False
    if candidate.width / candidate.height > config.max_aspect_ratio:
        return False
    return True


def deduplicate_person_candidates(
    detections: Sequence[Detection],
    config: PersonRecoveryConfig | None = None,
) -> list[Detection]:
    """Keep the highest-confidence box from overlapping person candidates."""
    config = config or PersonRecoveryConfig()
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda item: -item.confidence):
        if any(_is_duplicate(detection, existing, config) for existing in kept):
            continue
        kept.append(detection)
    return kept


def merge_recovered_persons(
    anchor_persons: Sequence[Detection],
    recovery_persons: Sequence[Detection],
    width: int,
    height: int,
    config: PersonRecoveryConfig | None = None,
) -> list[Detection]:
    """Add recovery boxes that are plausible and do not overlap anchor boxes."""
    config = config or PersonRecoveryConfig()
    anchors = list(anchor_persons)
    accepted: list[Detection] = []
    for candidate in sorted(recovery_persons, key=lambda item: -item.confidence):
        if len(accepted) >= config.max_recovered:
            break
        if not _is_plausible(candidate, width, height, config):
            continue
        if any(_is_duplicate(candidate, anchor, config) for anchor in anchors):
            continue
        if any(_is_duplicate(candidate, anchor, config) for anchor in accepted):
            continue
        accepted.append(replace(candidate, recovery_candidate=True))
    return [*anchors, *accepted]
