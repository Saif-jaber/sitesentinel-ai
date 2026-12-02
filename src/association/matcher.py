"""Worker-to-PPE spatial association for SiteSentinel AI (Phase 4).

The matcher consumes the independent detections produced by the Phase 3
pipeline. It does not run a third model, infer missing PPE, or make violation
decisions. Each person detection is treated as a worker candidate until it is
accepted, marked uncertain, or excluded as a duplicate person box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from src.detection import Detection, ImageDetectionResult

STATUS_ASSOCIATED = "associated"
STATUS_UNCERTAIN = "uncertain"
STATUS_NOT_ASSOCIATED = "not_associated"
PPE_CLASSES = ("helmet", "head", "vest")


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_detection(cls, detection: Detection) -> "Box":
        return cls(detection.x1, detection.y1, detection.x2, detection.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    def intersection_area(self, other: "Box") -> float:
        width = max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0.0, min(self.y2, other.y2) - max(self.y1, other.y1))
        return width * height

    def iou(self, other: "Box") -> float:
        intersection = self.intersection_area(other)
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def containment(self, other: "Box") -> float:
        area = other.area
        return self.intersection_area(other) / area if area > 0 else 0.0

    def expand(self, x_ratio: float, y_ratio: float) -> "Box":
        dx = self.width * x_ratio
        dy = self.height * y_ratio
        return Box(self.x1 - dx, self.y1 - dy, self.x2 + dx, self.y2 + dy)

    def to_list(self) -> list[float]:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)]


@dataclass
class AssociationConfig:
    person_margin_x: float = 0.08
    person_margin_y: float = 0.12
    min_containment: float = 0.20
    containment_saturation: float = 0.75

    head_max_y: float = 0.50
    head_ideal_y: float = 0.10
    head_max_x_offset: float = 0.48
    head_min_area_ratio: float = 0.002
    head_max_area_ratio: float = 0.45
    head_anchor_y: float = 0.10
    head_anchor_max_distance: float = 0.60

    vest_min_y: float = 0.15
    vest_max_y: float = 0.90
    vest_ideal_y: float = 0.50
    vest_max_x_offset: float = 0.48
    vest_min_area_ratio: float = 0.02
    vest_max_area_ratio: float = 0.80
    vest_anchor_y: float = 0.50
    vest_anchor_max_distance: float = 0.65

    accept_score: float = 0.58
    uncertain_score: float = 0.42
    ambiguity_margin: float = 0.07
    iou_saturation: float = 0.25

    region_weight: float = 0.30
    horizontal_weight: float = 0.18
    containment_weight: float = 0.17
    anchor_weight: float = 0.15
    center_weight: float = 0.08
    size_weight: float = 0.07
    iou_weight: float = 0.05

    person_duplicate_iou: float = 0.70
    person_duplicate_containment: float = 0.90
    person_duplicate_max_area_ratio: float = 0.85
    person_duplicate_center_distance: float = 0.30
    person_tiny_duplicate_area_ratio: float = 0.10

    same_class_duplicate_iou: float = 0.80
    cross_class_duplicate_iou: float = 0.80

    def __post_init__(self) -> None:
        for name in (
            "person_margin_x",
            "person_margin_y",
            "min_containment",
            "containment_saturation",
            "head_max_y",
            "head_ideal_y",
            "head_max_x_offset",
            "head_min_area_ratio",
            "head_max_area_ratio",
            "head_anchor_y",
            "head_anchor_max_distance",
            "vest_min_y",
            "vest_max_y",
            "vest_ideal_y",
            "vest_max_x_offset",
            "vest_min_area_ratio",
            "vest_max_area_ratio",
            "vest_anchor_y",
            "vest_anchor_max_distance",
            "accept_score",
            "uncertain_score",
            "ambiguity_margin",
            "iou_saturation",
            "person_duplicate_iou",
            "person_duplicate_containment",
            "person_duplicate_max_area_ratio",
            "person_duplicate_center_distance",
            "person_tiny_duplicate_area_ratio",
            "same_class_duplicate_iou",
            "cross_class_duplicate_iou",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            setattr(self, name, value)
        if not 0.0 <= self.accept_score <= 1.0:
            raise ValueError("accept_score must be between 0 and 1")
        if not 0.0 <= self.uncertain_score <= 1.0:
            raise ValueError("uncertain_score must be between 0 and 1")
        if self.uncertain_score > self.accept_score:
            raise ValueError("uncertain_score must be less than or equal to accept_score")
        for name in (
            "containment_saturation",
            "head_anchor_max_distance",
            "vest_anchor_max_distance",
            "iou_saturation",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.head_max_y <= 1.0:
            raise ValueError("head_max_y must be in (0, 1]")
        if not 0.0 < self.vest_max_y <= 1.0:
            raise ValueError("vest_max_y must be in (0, 1]")
        if self.vest_min_y >= self.vest_max_y:
            raise ValueError("vest_min_y must be less than vest_max_y")
        if self.vest_min_y >= self.vest_ideal_y or self.vest_ideal_y >= self.vest_max_y:
            raise ValueError("vest_ideal_y must be between vest_min_y and vest_max_y")
        for name in (
            "region_weight",
            "horizontal_weight",
            "containment_weight",
            "anchor_weight",
            "center_weight",
            "size_weight",
            "iou_weight",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            setattr(self, name, value)
        if sum(
            getattr(self, name)
            for name in (
                "region_weight",
                "horizontal_weight",
                "containment_weight",
                "anchor_weight",
                "center_weight",
                "size_weight",
                "iou_weight",
            )
        ) <= 0.0:
            raise ValueError("association score weights must have a positive sum")


@dataclass
class GeometryMetrics:
    iou: float
    containment: float
    expanded_containment: float
    center_inside: bool
    rel_cx: float
    rel_cy: float
    area_ratio: float
    anchor_distance: float


@dataclass
class Candidate:
    worker: "WorkerAssociation"
    detection_record: "DetectionRecord"
    score: float
    metrics: GeometryMetrics
    ambiguous: bool = False


@dataclass
class AssociationLink:
    detection_id: str | None = None
    detection: Detection | None = None
    score: float | None = None
    status: str = STATUS_NOT_ASSOCIATED
    reason: str = "no_candidate"

    @property
    def detection_confidence(self) -> float | None:
        return self.detection.confidence if self.detection is not None else None

    def to_dict(self) -> dict:
        payload = {
            "detection_id": self.detection_id,
            "detection_confidence": (
                round(float(self.detection_confidence), 6)
                if self.detection_confidence is not None
                else None
            ),
            "association_score": round(float(self.score), 6) if self.score is not None else None,
            "association_status": self.status,
            "reason": self.reason,
        }
        if self.detection is not None:
            payload["bbox"] = Box.from_detection(self.detection).to_list()
        return payload


@dataclass
class PersonRecord:
    person_detection_id: str
    detection: Detection
    worker_id: str | None = None
    duplicate_of_person_detection_id: str | None = None
    duplicate_of_worker_id: str | None = None
    duplicate_reason: str | None = None

    @property
    def box(self) -> Box:
        return Box.from_detection(self.detection)

    def to_dict(self) -> dict:
        payload = {
            "person_detection_id": self.person_detection_id,
            "worker_id": self.worker_id,
            "person_confidence": round(float(self.detection.confidence), 6),
            "bbox": self.box.to_list(),
            "duplicate_of_person_detection_id": self.duplicate_of_person_detection_id,
            "duplicate_of_worker_id": self.duplicate_of_worker_id,
            "duplicate_reason": self.duplicate_reason,
        }
        if self.detection.partial_candidate:
            payload["partial_candidate"] = True
        if self.detection.recovery_candidate:
            payload["recovery_candidate"] = True
        return payload


@dataclass
class DuplicatePerson:
    person_detection_id: str
    duplicate_of_person_detection_id: str
    duplicate_of_worker_id: str
    person_confidence: float
    bbox: list[float]
    reason: str

    def to_dict(self) -> dict:
        return {
            "person_detection_id": self.person_detection_id,
            "duplicate_of_person_detection_id": self.duplicate_of_person_detection_id,
            "duplicate_of_worker_id": self.duplicate_of_worker_id,
            "person_confidence": round(float(self.person_confidence), 6),
            "bbox": self.bbox,
            "reason": self.reason,
        }


@dataclass
class DetectionRecord:
    detection_id: str
    detection: Detection
    assigned_worker_id: str | None = None
    association_score: float | None = None
    status: str = STATUS_NOT_ASSOCIATED
    reason: str = "no_candidate"

    @property
    def box(self) -> Box:
        return Box.from_detection(self.detection)

    def to_dict(self) -> dict:
        return {
            "detection_id": self.detection_id,
            "class_name": self.detection.class_name,
            "confidence": round(float(self.detection.confidence), 6),
            "bbox": self.box.to_list(),
            "assigned_worker_id": self.assigned_worker_id,
            "association_score": (
                round(float(self.association_score), 6)
                if self.association_score is not None
                else None
            ),
            "association_status": self.status,
            "reason": self.reason,
        }


@dataclass
class WorkerAssociation:
    worker_id: str
    person_detection_id: str
    person: Detection
    helmet: AssociationLink = field(default_factory=AssociationLink)
    head: AssociationLink = field(default_factory=AssociationLink)
    vest: AssociationLink = field(default_factory=AssociationLink)

    @property
    def box(self) -> Box:
        return Box.from_detection(self.person)

    @property
    def links(self) -> list[AssociationLink]:
        return [self.helmet, self.head, self.vest]

    @property
    def overall_status(self) -> str:
        statuses = [link.status for link in self.links]
        if STATUS_UNCERTAIN in statuses:
            return STATUS_UNCERTAIN
        if STATUS_ASSOCIATED in statuses:
            return STATUS_ASSOCIATED
        return STATUS_NOT_ASSOCIATED

    @property
    def overall_score(self) -> float | None:
        scores = [link.score for link in self.links if link.score is not None]
        return max(scores) if scores else None

    def to_dict(self) -> dict:
        payload = {
            "worker_id": self.worker_id,
            "worker_candidate": True,
            "identity_confirmed": False,
            "person_detection_id": self.person_detection_id,
            "person_confidence": round(float(self.person.confidence), 6),
            "person_bbox": self.box.to_list(),
            "helmet": self.helmet.to_dict(),
            "head": self.head.to_dict(),
            "vest": self.vest.to_dict(),
            "overall_status": self.overall_status,
            "overall_score": (
                round(float(self.overall_score), 6)
                if self.overall_score is not None
                else None
            ),
        }
        if self.person.partial_candidate:
            payload["partial_candidate"] = True
        return payload


@dataclass
class ImageAssociationResult:
    image_path: Path
    width: int
    height: int
    persons: list[PersonRecord]
    duplicates: list[DuplicatePerson]
    workers: list[WorkerAssociation]
    detections: list[DetectionRecord]

    def count_links(self, class_name: str, status: str) -> int:
        return sum(
            1
            for worker in self.workers
            if getattr(worker, class_name).status == status
        )

    def count_detections(self, class_name: str) -> int:
        return sum(1 for det in self.detections if det.detection.class_name == class_name)

    def count_assigned_detections(self, class_name: str) -> int:
        return sum(
            1
            for det in self.detections
            if det.detection.class_name == class_name and det.assigned_worker_id is not None
        )

    def count_workers_with_link(self, class_name: str) -> int:
        return sum(
            1 for worker in self.workers if getattr(worker, class_name).detection_id is not None
        )

    def to_dict(self) -> dict:
        return {
            "image": str(self.image_path),
            "width": self.width,
            "height": self.height,
            "person_detections": [person.to_dict() for person in self.persons],
            "duplicate_persons": [dup.to_dict() for dup in self.duplicates],
            "workers": [worker.to_dict() for worker in self.workers],
            "ppe_detections": [det.to_dict() for det in self.detections],
        }


def _horizontal_score(rel_cx: float, max_offset: float) -> float:
    if max_offset <= 0:
        return 0.0
    return max(0.0, 1.0 - abs(rel_cx - 0.5) / max_offset)


def _size_score(ratio: float, minimum: float, maximum: float) -> float:
    if ratio < minimum:
        return max(0.0, ratio / minimum) if minimum > 0 else 0.0
    if ratio > maximum:
        return max(0.0, maximum / ratio) if ratio > 0 else 0.0
    return 1.0


def _head_region_score(rel_cy: float, ideal: float, maximum: float) -> float:
    if rel_cy <= ideal:
        return 1.0
    return max(0.0, 1.0 - (rel_cy - ideal) / (maximum - ideal)) if maximum > ideal else 0.0


def _torso_region_score(rel_cy: float, minimum: float, ideal: float, maximum: float) -> float:
    if rel_cy < minimum or rel_cy > maximum:
        return 0.0
    if rel_cy < ideal:
        return max(0.0, 1.0 - (ideal - rel_cy) / (ideal - minimum)) if ideal > minimum else 0.0
    if rel_cy > ideal:
        return max(0.0, 1.0 - (rel_cy - ideal) / (maximum - ideal)) if maximum > ideal else 0.0
    return 1.0


def score_candidate(
    person: Detection,
    detection: Detection,
    config: AssociationConfig,
) -> tuple[float, GeometryMetrics] | None:
    """Return an association score and geometry metrics, or None if gated out."""
    if detection.class_name not in PPE_CLASSES:
        return None
    person_box = Box.from_detection(person)
    detection_box = Box.from_detection(detection)
    if person_box.area <= 0 or detection_box.area <= 0:
        return None

    expanded = person_box.expand(config.person_margin_x, config.person_margin_y)
    intersection = person_box.intersection_area(detection_box)
    expanded_intersection = expanded.intersection_area(detection_box)
    union = person_box.area + detection_box.area - intersection
    iou = intersection / union if union > 0 else 0.0
    containment = intersection / detection_box.area
    expanded_containment = expanded_intersection / detection_box.area
    center = detection_box.center
    rel_cx = (center[0] - person_box.x1) / person_box.width if person_box.width > 0 else 0.0
    rel_cy = (center[1] - person_box.y1) / person_box.height if person_box.height > 0 else 0.0
    area_ratio = detection_box.area / person_box.area
    center_inside = (
        expanded.x1 <= center[0] <= expanded.x2
        and expanded.y1 <= center[1] <= expanded.y2
    )

    if expanded_containment < config.min_containment and not center_inside:
        return None

    if detection.class_name in ("helmet", "head"):
        if rel_cy > config.head_max_y:
            return None
        if abs(rel_cx - 0.5) > config.head_max_x_offset:
            return None
        if not (
            config.head_min_area_ratio
            <= area_ratio
            <= config.head_max_area_ratio
        ):
            return None
        ideal_y = config.head_ideal_y
        maximum_y = config.head_max_y
        anchor_y_ratio = config.head_anchor_y
        anchor_max_distance = config.head_anchor_max_distance
        region = _head_region_score(rel_cy, ideal_y, maximum_y)
    else:
        if not (config.vest_min_y <= rel_cy <= config.vest_max_y):
            return None
        if abs(rel_cx - 0.5) > config.vest_max_x_offset:
            return None
        if not (
            config.vest_min_area_ratio
            <= area_ratio
            <= config.vest_max_area_ratio
        ):
            return None
        anchor_y_ratio = config.vest_anchor_y
        anchor_max_distance = config.vest_anchor_max_distance
        region = _torso_region_score(
            rel_cy,
            config.vest_min_y,
            config.vest_ideal_y,
            config.vest_max_y,
        )

    horizontal = _horizontal_score(
        rel_cx,
        config.head_max_x_offset
        if detection.class_name in ("helmet", "head")
        else config.vest_max_x_offset,
    )
    containment_score = min(1.0, expanded_containment / config.containment_saturation)
    anchor_x = person_box.x1 + 0.5 * person_box.width
    anchor_y = person_box.y1 + anchor_y_ratio * person_box.height
    anchor_distance = math.dist(center, (anchor_x, anchor_y)) / person_box.height
    anchor_score = max(0.0, 1.0 - anchor_distance / anchor_max_distance)
    center_score = 1.0 if center_inside else 0.0
    size_score = _size_score(
        area_ratio,
        config.head_min_area_ratio
        if detection.class_name in ("helmet", "head")
        else config.vest_min_area_ratio,
        config.head_max_area_ratio
        if detection.class_name in ("helmet", "head")
        else config.vest_max_area_ratio,
    )
    iou_score = min(1.0, iou / config.iou_saturation)

    weights = (
        config.region_weight,
        config.horizontal_weight,
        config.containment_weight,
        config.anchor_weight,
        config.center_weight,
        config.size_weight,
        config.iou_weight,
    )
    total_weight = sum(weights)
    score = (
        config.region_weight * region
        + config.horizontal_weight * horizontal
        + config.containment_weight * containment_score
        + config.anchor_weight * anchor_score
        + config.center_weight * center_score
        + config.size_weight * size_score
        + config.iou_weight * iou_score
    ) / total_weight

    metrics = GeometryMetrics(
        iou=iou,
        containment=containment,
        expanded_containment=expanded_containment,
        center_inside=center_inside,
        rel_cx=rel_cx,
        rel_cy=rel_cy,
        area_ratio=area_ratio,
        anchor_distance=anchor_distance,
    )
    return score, metrics


def _reading_order(detection: Detection) -> tuple[float, float, float]:
    return (detection.y1, detection.x1, -detection.confidence)


def _assign_person_ids(persons: Sequence[Detection]) -> list[PersonRecord]:
    ordered = sorted(persons, key=_reading_order)
    return [
        PersonRecord(person_detection_id=f"P{index:03d}", detection=detection)
        for index, detection in enumerate(ordered, 1)
    ]


def _deduplicate_persons(
    persons: Sequence[PersonRecord],
    config: AssociationConfig,
) -> tuple[list[PersonRecord], list[DuplicatePerson]]:
    ordered = sorted(persons, key=lambda record: (-record.detection.confidence, *_reading_order(record.detection)))
    kept: list[PersonRecord] = []
    duplicates: list[DuplicatePerson] = []

    for record in ordered:
        box = record.box
        duplicate_of: PersonRecord | None = None
        duplicate_reason: str | None = None
        for candidate in kept:
            other = candidate.box
            intersection = box.intersection_area(other)
            smaller_area = min(box.area, other.area)
            if smaller_area <= 0:
                continue
            iou = box.iou(other)
            smaller_containment = intersection / smaller_area
            area_ratio = smaller_area / max(box.area, other.area)
            center_distance = math.dist(box.center, other.center) / max(box.height, other.height)
            if iou >= config.person_duplicate_iou:
                duplicate_of = candidate
                duplicate_reason = "person_iou"
                break
            if smaller_containment >= config.person_duplicate_containment and (
                (
                    area_ratio <= config.person_duplicate_max_area_ratio
                    and center_distance <= config.person_duplicate_center_distance
                )
                or area_ratio <= config.person_tiny_duplicate_area_ratio
            ):
                duplicate_of = candidate
                duplicate_reason = "person_containment"
                break
        if duplicate_of is None:
            kept.append(record)
        else:
            duplicates.append(
                DuplicatePerson(
                    person_detection_id=record.person_detection_id,
                    duplicate_of_person_detection_id=duplicate_of.person_detection_id,
                    duplicate_of_worker_id="",
                    person_confidence=record.detection.confidence,
                    bbox=box.to_list(),
                    reason=duplicate_reason or "person_duplicate",
                )
            )
    return kept, duplicates


def _assign_worker_ids(
    persons: Sequence[PersonRecord],
    duplicates: Sequence[DuplicatePerson],
) -> list[WorkerAssociation]:
    ordered = sorted(persons, key=lambda record: _reading_order(record.detection))
    worker_by_person_id: dict[str, str] = {}
    workers: list[WorkerAssociation] = []
    for index, record in enumerate(ordered, 1):
        worker_id = f"W{index:03d}"
        record.worker_id = worker_id
        worker_by_person_id[record.person_detection_id] = worker_id
        workers.append(
            WorkerAssociation(
                worker_id=worker_id,
                person_detection_id=record.person_detection_id,
                person=record.detection,
            )
        )
    for duplicate in duplicates:
        duplicate.duplicate_of_worker_id = worker_by_person_id.get(
            duplicate.duplicate_of_person_detection_id, ""
        )
    for record in persons:
        if record.worker_id is None:
            duplicate = next(
                (item for item in duplicates if item.person_detection_id == record.person_detection_id),
                None,
            )
            if duplicate is not None:
                record.duplicate_of_person_detection_id = duplicate.duplicate_of_person_detection_id
                record.duplicate_of_worker_id = duplicate.duplicate_of_worker_id
                record.duplicate_reason = duplicate.reason
    return workers


def _assign_ppe_ids(detections: Sequence[Detection]) -> list[DetectionRecord]:
    ordered = sorted(detections, key=lambda det: (det.class_id, *_reading_order(det)))
    return [
        DetectionRecord(detection_id=f"D{index:03d}", detection=detection)
        for index, detection in enumerate(ordered, 1)
    ]


def _build_link(candidate: Candidate | None, status: str, reason: str) -> AssociationLink:
    if candidate is None:
        return AssociationLink(status=STATUS_NOT_ASSOCIATED, reason=reason)
    return AssociationLink(
        detection_id=candidate.detection_record.detection_id,
        detection=candidate.detection_record.detection,
        score=candidate.score,
        status=status,
        reason=reason,
    )


def _mark_conflicts(
    workers: Sequence[WorkerAssociation],
    detections: Sequence[DetectionRecord],
    config: AssociationConfig,
) -> None:
    for worker in workers:
        if worker.helmet.detection_id is not None and worker.head.detection_id is not None:
            for link in (worker.helmet, worker.head):
                if link.status != STATUS_NOT_ASSOCIATED:
                    link.status = STATUS_UNCERTAIN
                    link.reason = "worker_has_both_helmet_and_head"

    records_by_id = {record.detection_id: record for record in detections}
    detection_ids = sorted(records_by_id)
    for index, first_id in enumerate(detection_ids):
        first = records_by_id[first_id]
        first_class = first.detection.class_name
        if first_class not in PPE_CLASSES:
            continue
        for second_id in detection_ids[index + 1:]:
            second = records_by_id[second_id]
            second_class = second.detection.class_name
            if second_class not in PPE_CLASSES:
                continue
            if first_class == second_class:
                if first.box.iou(second.box) < config.same_class_duplicate_iou:
                    continue
                reason = "same_class_duplicate"
                link_classes = (first_class,)
            else:
                if {first_class, second_class} != {"helmet", "head"}:
                    continue
                if first.box.iou(second.box) < config.cross_class_duplicate_iou:
                    continue
                reason = "cross_class_duplicate"
                link_classes = ("helmet", "head")
            for record in (first, second):
                if record.assigned_worker_id is not None:
                    record.status = STATUS_UNCERTAIN
                record.reason = reason
            for worker in workers:
                for class_name in link_classes:
                    link = getattr(worker, class_name)
                    if link.detection_id in (first_id, second_id) and link.status != STATUS_NOT_ASSOCIATED:
                        link.status = STATUS_UNCERTAIN
                        link.reason = reason


def associate_image(
    result: ImageDetectionResult,
    config: AssociationConfig | None = None,
) -> ImageAssociationResult:
    """Associate PPE detections with person detections in one image."""
    config = config or AssociationConfig()
    persons = [det for det in result.detections if det.detector == "person_coco"]
    ppe_detections = [det for det in result.detections if det.detector == "ppe_custom"]

    person_records = _assign_person_ids(persons)
    kept_persons, duplicates = _deduplicate_persons(person_records, config)
    workers = _assign_worker_ids(kept_persons, duplicates)
    detection_records = _assign_ppe_ids(ppe_detections)
    worker_by_id = {worker.worker_id: worker for worker in workers}

    candidates_by_class: dict[str, list[Candidate]] = {name: [] for name in PPE_CLASSES}
    for record in detection_records:
        if record.detection.class_name not in candidates_by_class:
            continue
        worker_candidates: list[Candidate] = []
        for worker in workers:
            scored = score_candidate(worker.person, record.detection, config)
            if scored is None:
                continue
            score, metrics = scored
            worker_candidates.append(
                Candidate(
                    worker=worker,
                    detection_record=record,
                    score=score,
                    metrics=metrics,
                )
            )
        worker_candidates.sort(key=lambda item: item.score, reverse=True)
        if len(worker_candidates) >= 2:
            top, second = worker_candidates[0], worker_candidates[1]
            if (
                second.score >= config.uncertain_score
                and second.score >= top.score - config.ambiguity_margin
            ):
                top.ambiguous = True
                second.ambiguous = True
        candidates_by_class[record.detection.class_name].extend(worker_candidates)

    assigned: dict[tuple[str, str], Candidate] = {}
    for class_name, candidates in candidates_by_class.items():
        candidates.sort(
            key=lambda item: (
                -item.score,
                -item.detection_record.detection.confidence,
                item.worker.worker_id,
            )
        )
        used_detections: set[str] = set()
        used_workers: set[str] = set()
        for candidate in candidates:
            if candidate.score < config.uncertain_score:
                break
            detection_id = candidate.detection_record.detection_id
            if detection_id in used_detections or candidate.worker.worker_id in used_workers:
                continue
            used_detections.add(detection_id)
            used_workers.add(candidate.worker.worker_id)
            assigned[(candidate.worker.worker_id, class_name)] = candidate
            candidate.detection_record.assigned_worker_id = candidate.worker.worker_id
            candidate.detection_record.association_score = candidate.score
            if candidate.score >= config.accept_score and not candidate.ambiguous:
                candidate.detection_record.status = STATUS_ASSOCIATED
                candidate.detection_record.reason = "associated"
            else:
                candidate.detection_record.status = STATUS_UNCERTAIN
                candidate.detection_record.reason = (
                    "ambiguous_between_workers" if candidate.ambiguous else "low_score"
                )

    for worker in workers:
        for class_name in PPE_CLASSES:
            candidate = assigned.get((worker.worker_id, class_name))
            if candidate is None:
                link = AssociationLink(status=STATUS_NOT_ASSOCIATED, reason="no_candidate")
            elif candidate.detection_record.status == STATUS_ASSOCIATED:
                link = _build_link(candidate, STATUS_ASSOCIATED, "associated")
            else:
                link = _build_link(
                    candidate,
                    STATUS_UNCERTAIN,
                    candidate.detection_record.reason,
                )
            setattr(worker, class_name, link)

    _mark_conflicts(workers, detection_records, config)
    for record in detection_records:
        if record.assigned_worker_id is not None:
            worker = worker_by_id[record.assigned_worker_id]
            for link in worker.links:
                if link.detection_id == record.detection_id:
                    record.status = link.status
                    record.reason = link.reason
                    break

    return ImageAssociationResult(
        image_path=result.image_path,
        width=result.width,
        height=result.height,
        persons=person_records,
        duplicates=duplicates,
        workers=workers,
        detections=detection_records,
    )


def summary_rows(results: Sequence[ImageAssociationResult]) -> list[dict]:
    rows: list[dict] = []
    for result in results:
        rows.append(
            {
                "image": str(result.image_path),
                "width": result.width,
                "height": result.height,
                "person_detections": len(result.persons),
                "duplicate_persons": len(result.duplicates),
                "workers": len(result.workers),
                "helmet_detections": result.count_detections("helmet"),
                "helmet_assigned_detections": result.count_assigned_detections("helmet"),
                "helmet_unassigned_detections": (
                    result.count_detections("helmet")
                    - result.count_assigned_detections("helmet")
                ),
                "helmet_associated_links": result.count_links("helmet", STATUS_ASSOCIATED),
                "helmet_uncertain_links": result.count_links("helmet", STATUS_UNCERTAIN),
                "helmet_workers_without_link": (
                    len(result.workers) - result.count_workers_with_link("helmet")
                ),
                "head_detections": result.count_detections("head"),
                "head_assigned_detections": result.count_assigned_detections("head"),
                "head_unassigned_detections": (
                    result.count_detections("head")
                    - result.count_assigned_detections("head")
                ),
                "head_associated_links": result.count_links("head", STATUS_ASSOCIATED),
                "head_uncertain_links": result.count_links("head", STATUS_UNCERTAIN),
                "head_workers_without_link": (
                    len(result.workers) - result.count_workers_with_link("head")
                ),
                "vest_detections": result.count_detections("vest"),
                "vest_assigned_detections": result.count_assigned_detections("vest"),
                "vest_unassigned_detections": (
                    result.count_detections("vest")
                    - result.count_assigned_detections("vest")
                ),
                "vest_associated_links": result.count_links("vest", STATUS_ASSOCIATED),
                "vest_uncertain_links": result.count_links("vest", STATUS_UNCERTAIN),
                "vest_workers_without_link": (
                    len(result.workers) - result.count_workers_with_link("vest")
                ),
                "workers_with_any_link": sum(
                    1 for worker in result.workers if any(link.detection_id for link in worker.links)
                ),
                "workers_fully_associated": sum(
                    1 for worker in result.workers if worker.overall_status == STATUS_ASSOCIATED
                ),
                "workers_with_uncertainty": sum(
                    1 for worker in result.workers if worker.overall_status == STATUS_UNCERTAIN
                ),
                "workers_not_associated": sum(
                    1 for worker in result.workers if worker.overall_status == STATUS_NOT_ASSOCIATED
                ),
            }
        )
    return rows


def aggregate_stats(results: Sequence[ImageAssociationResult]) -> dict:
    rows = summary_rows(results)
    total_workers = sum(row["workers"] for row in rows)
    stats = {
        "images": len(results),
        "person_detections": sum(row["person_detections"] for row in rows),
        "duplicate_persons_excluded": sum(row["duplicate_persons"] for row in rows),
        "workers": total_workers,
        "ppe_detections": sum(len(result.detections) for result in results),
        "workers_with_any_link": sum(row["workers_with_any_link"] for row in rows),
        "workers_fully_associated": sum(row["workers_fully_associated"] for row in rows),
        "workers_with_uncertainty": sum(row["workers_with_uncertainty"] for row in rows),
        "workers_not_associated": sum(row["workers_not_associated"] for row in rows),
        "ambiguous_detections": sum(
            1
            for result in results
            for record in result.detections
            if record.reason == "ambiguous_between_workers"
        ),
        "conflict_detections": sum(
            1
            for result in results
            for record in result.detections
            if record.reason
            in {
                "cross_class_duplicate",
                "same_class_duplicate",
                "worker_has_both_helmet_and_head",
            }
        ),
    }
    for class_name in PPE_CLASSES:
        detections = sum(result.count_detections(class_name) for result in results)
        assigned = sum(result.count_assigned_detections(class_name) for result in results)
        stats[class_name] = {
            "detections": detections,
            "assigned_detections": assigned,
            "unassigned_detections": detections - assigned,
            "associated_links": sum(
                result.count_links(class_name, STATUS_ASSOCIATED) for result in results
            ),
            "uncertain_links": sum(
                result.count_links(class_name, STATUS_UNCERTAIN) for result in results
            ),
            "workers_without_link": sum(
                len(result.workers) - result.count_workers_with_link(class_name)
                for result in results
            ),
        }
    scores = [
        link.score
        for result in results
        for worker in result.workers
        for link in worker.links
        if link.status == STATUS_ASSOCIATED and link.score is not None
    ]
    if scores:
        stats["associated_score_mean"] = sum(scores) / len(scores)
        ordered = sorted(scores)
        middle = len(ordered) // 2
        stats["associated_score_median"] = (
            ordered[middle]
            if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )
        stats["associated_score_min"] = min(scores)
        stats["associated_score_max"] = max(scores)
    else:
        stats["associated_score_mean"] = None
        stats["associated_score_median"] = None
        stats["associated_score_min"] = None
        stats["associated_score_max"] = None
    return stats


def unique_stems(paths: Iterable[Path]) -> dict[Path, str]:
    used: dict[str, int] = {}
    mapping: dict[Path, str] = {}
    for path in paths:
        stem = path.stem
        count = used.get(stem, 0) + 1
        used[stem] = count
        mapping[path] = stem if count == 1 else f"{stem}_{count}"
    return mapping
