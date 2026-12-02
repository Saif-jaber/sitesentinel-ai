"""Worker-level safety violation inference for SiteSentinel AI (Phase 5).

The module consumes Phase 4 association results. It does not run detectors,
retrain models, infer a NoVest class, or claim absolute compliance. A verdict
is a conservative, image-level assessment that must be reviewed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from src.association.matcher import (
    STATUS_ASSOCIATED,
    STATUS_UNCERTAIN,
    Box,
    ImageAssociationResult,
    WorkerAssociation,
)

ITEM_PRESENT = "PRESENT"
ITEM_POTENTIAL_MISSING = "POTENTIAL_MISSING"
ITEM_UNCERTAIN = "UNCERTAIN"

OVERALL_COMPLIANT = "COMPLIANT"
OVERALL_MISSING_HELMET = "POTENTIAL_MISSING_HELMET"
OVERALL_MISSING_VEST = "POTENTIAL_MISSING_VEST"
OVERALL_MISSING_BOTH = "POTENTIAL_MISSING_BOTH"
OVERALL_UNCERTAIN = "UNCERTAIN"

OVERALL_STATUSES = (
    OVERALL_COMPLIANT,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_MISSING_BOTH,
    OVERALL_UNCERTAIN,
)


@dataclass
class ViolationConfig:
    min_person_confidence: float = 0.35
    min_association_score: float = 0.58
    min_ppe_evidence_confidence: float = 0.25

    min_person_height_ratio: float = 0.08
    min_person_visible_ratio: float = 0.70
    max_person_aspect_ratio: float = 1.20
    torso_top_ratio: float = 0.20
    torso_bottom_ratio: float = 0.80
    min_torso_visible_ratio: float = 0.60
    max_torso_person_overlap: float = 0.35

    require_scene_vest_support: bool = True
    min_scene_vest_count: int = 1
    min_vest_scene_confidence: float = 0.25
    require_scene_head_evidence: bool = True
    min_scene_head_count: int = 1
    vest_torso_containment: float = 0.50
    helmet_head_iou: float = 0.30

    def __post_init__(self) -> None:
        for name in (
            "min_person_confidence",
            "min_association_score",
            "min_ppe_evidence_confidence",
            "min_person_height_ratio",
            "min_person_visible_ratio",
            "max_person_aspect_ratio",
            "torso_top_ratio",
            "torso_bottom_ratio",
            "min_torso_visible_ratio",
            "max_torso_person_overlap",
            "min_vest_scene_confidence",
            "vest_torso_containment",
            "helmet_head_iou",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            setattr(self, name, value)
        for name in (
            "min_person_confidence",
            "min_association_score",
            "min_ppe_evidence_confidence",
            "min_person_visible_ratio",
            "torso_top_ratio",
            "torso_bottom_ratio",
            "min_torso_visible_ratio",
            "max_torso_person_overlap",
            "min_vest_scene_confidence",
            "vest_torso_containment",
            "helmet_head_iou",
        ):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0.0 < self.torso_top_ratio < self.torso_bottom_ratio <= 1.0:
            raise ValueError("torso top/bottom ratios must satisfy 0 < top < bottom <= 1")
        if self.min_person_height_ratio <= 0.0:
            raise ValueError("min_person_height_ratio must be positive")
        if self.max_person_aspect_ratio <= 0.0:
            raise ValueError("max_person_aspect_ratio must be positive")
        if self.min_scene_vest_count < 0:
            raise ValueError("min_scene_vest_count must be non-negative")
        self.min_scene_vest_count = int(self.min_scene_vest_count)
        if not isinstance(self.require_scene_vest_support, bool):
            raise ValueError("require_scene_vest_support must be a bool")
        if self.min_scene_head_count < 0:
            raise ValueError("min_scene_head_count must be non-negative")
        self.min_scene_head_count = int(self.min_scene_head_count)
        if not isinstance(self.require_scene_head_evidence, bool):
            raise ValueError("require_scene_head_evidence must be a bool")


@dataclass
class PersonVisibility:
    person_confidence: float
    person_height_ratio: float
    person_aspect_ratio: float
    person_visible_ratio: float
    torso_visible_ratio: float
    torso_max_person_overlap: float
    person_reliable: bool
    torso_evidence_sufficient: bool
    person_reliability_reasons: list[str] = field(default_factory=list)
    torso_evidence_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "person_confidence": round(float(self.person_confidence), 6),
            "person_height_ratio": round(float(self.person_height_ratio), 6),
            "person_aspect_ratio": round(float(self.person_aspect_ratio), 6),
            "person_visible_ratio": round(float(self.person_visible_ratio), 6),
            "torso_visible_ratio": round(float(self.torso_visible_ratio), 6),
            "torso_max_person_overlap": round(
                float(self.torso_max_person_overlap), 6
            ),
            "person_reliable": self.person_reliable,
            "torso_evidence_sufficient": self.torso_evidence_sufficient,
            "person_reliability_reasons": list(self.person_reliability_reasons),
            "torso_evidence_reasons": list(self.torso_evidence_reasons),
        }


@dataclass
class ItemAssessment:
    status: str
    reason: str
    explanation: str
    linked_detection_id: str | None = None
    linked_detection_confidence: float | None = None
    linked_association_score: float | None = None
    linked_association_status: str | None = None
    evidence_detection_id: str | None = None
    evidence_detection_confidence: float | None = None
    evidence_association_score: float | None = None
    evidence_bbox: list[float] | None = None
    competing_detection_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "explanation": self.explanation,
            "linked_detection_id": self.linked_detection_id,
            "linked_detection_confidence": (
                round(float(self.linked_detection_confidence), 6)
                if self.linked_detection_confidence is not None
                else None
            ),
            "linked_association_score": (
                round(float(self.linked_association_score), 6)
                if self.linked_association_score is not None
                else None
            ),
            "linked_association_status": self.linked_association_status,
            "evidence_detection_id": self.evidence_detection_id,
            "evidence_detection_confidence": (
                round(float(self.evidence_detection_confidence), 6)
                if self.evidence_detection_confidence is not None
                else None
            ),
            "evidence_association_score": (
                round(float(self.evidence_association_score), 6)
                if self.evidence_association_score is not None
                else None
            ),
            "evidence_bbox": self.evidence_bbox,
            "competing_detection_ids": list(self.competing_detection_ids),
        }


@dataclass
class WorkerViolationAssessment:
    worker_id: str
    person_detection_id: str
    person_confidence: float
    person_bbox: list[float]
    helmet: ItemAssessment
    vest: ItemAssessment
    overall_status: str
    overall_reason: str
    violation_reasons: list[str]
    visibility: PersonVisibility
    scene_vest_evidence_count: int
    scene_vest_support: bool
    scene_head_evidence_count: int
    scene_head_support: bool
    head_detection_id: str | None = None
    head_detection_confidence: float | None = None
    head_association_score: float | None = None
    head_association_status: str | None = None
    head_bbox: list[float] | None = None
    head_reason: str = "no_candidate"

    @property
    def relevant_ppe_detection_ids(self) -> list[str]:
        ids: list[str] = []
        for value in (
            self.helmet.linked_detection_id,
            self.helmet.evidence_detection_id,
            *self.helmet.competing_detection_ids,
            self.vest.linked_detection_id,
            self.vest.evidence_detection_id,
            *self.vest.competing_detection_ids,
            self.head_detection_id,
        ):
            if value and value not in ids:
                ids.append(value)
        return ids

    def to_dict(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "worker_candidate": True,
            "identity_confirmed": False,
            "person_detection_id": self.person_detection_id,
            "person_confidence": round(float(self.person_confidence), 6),
            "person_bbox": self.person_bbox,
            "helmet": self.helmet.to_dict(),
            "head_evidence": {
                "detection_id": self.head_detection_id,
                "detection_confidence": (
                    round(float(self.head_detection_confidence), 6)
                    if self.head_detection_confidence is not None
                    else None
                ),
                "association_score": (
                    round(float(self.head_association_score), 6)
                    if self.head_association_score is not None
                    else None
                ),
                "association_status": self.head_association_status,
                "reason": self.head_reason,
                "bbox": self.head_bbox,
            },
            "vest": self.vest.to_dict(),
            "overall_status": self.overall_status,
            "overall_reason": self.overall_reason,
            "violation_reasons": list(self.violation_reasons),
            "relevant_ppe_detection_ids": self.relevant_ppe_detection_ids,
            "visibility": self.visibility.to_dict(),
            "scene_vest_evidence_count": self.scene_vest_evidence_count,
            "scene_vest_support": self.scene_vest_support,
            "scene_head_evidence_count": self.scene_head_evidence_count,
            "scene_head_support": self.scene_head_support,
            "confidence": {
                "person_confidence": round(float(self.person_confidence), 6),
                "helmet_detection_confidence": (
                    round(float(self.helmet.linked_detection_confidence), 6)
                    if self.helmet.linked_detection_confidence is not None
                    else None
                ),
                "helmet_association_score": (
                    round(float(self.helmet.linked_association_score), 6)
                    if self.helmet.linked_association_score is not None
                    else None
                ),
                "head_detection_confidence": (
                    round(float(self.head_detection_confidence), 6)
                    if self.head_detection_confidence is not None
                    else None
                ),
                "head_association_score": (
                    round(float(self.head_association_score), 6)
                    if self.head_association_score is not None
                    else None
                ),
                "vest_detection_confidence": (
                    round(float(self.vest.linked_detection_confidence), 6)
                    if self.vest.linked_detection_confidence is not None
                    else None
                ),
                "vest_association_score": (
                    round(float(self.vest.linked_association_score), 6)
                    if self.vest.linked_association_score is not None
                    else None
                ),
                "calibrated_violation_probability": None,
            },
        }


@dataclass
class ImageViolationResult:
    image_path: Path
    width: int
    height: int
    workers: list[WorkerViolationAssessment]
    scene_vest_evidence_count: int
    scene_head_evidence_count: int

    def count_status(self, status: str) -> int:
        return sum(1 for worker in self.workers if worker.overall_status == status)

    def to_dict(self) -> dict:
        return {
            "image": str(self.image_path),
            "width": self.width,
            "height": self.height,
            "scene_vest_evidence_count": self.scene_vest_evidence_count,
            "scene_head_evidence_count": self.scene_head_evidence_count,
            "worker_count": len(self.workers),
            "status_counts": {
                status: self.count_status(status) for status in OVERALL_STATUSES
            },
            "workers": [worker.to_dict() for worker in self.workers],
        }


def _clip_box(box: Box, width: int, height: int) -> Box:
    return Box(
        max(0.0, box.x1),
        max(0.0, box.y1),
        min(float(width), box.x2),
        min(float(height), box.y2),
    )


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _torso_box(worker: WorkerAssociation, config: ViolationConfig) -> Box:
    box = worker.box
    return Box(
        box.x1,
        box.y1 + config.torso_top_ratio * box.height,
        box.x2,
        box.y1 + config.torso_bottom_ratio * box.height,
    )


def assess_visibility(
    worker: WorkerAssociation,
    workers: Sequence[WorkerAssociation],
    width: int,
    height: int,
    config: ViolationConfig,
) -> PersonVisibility:
    box = worker.box
    if box.area <= 0 or width <= 0 or height <= 0:
        return PersonVisibility(
            person_confidence=float(worker.person.confidence),
            person_height_ratio=0.0,
            person_aspect_ratio=0.0,
            person_visible_ratio=0.0,
            torso_visible_ratio=0.0,
            torso_max_person_overlap=0.0,
            person_reliable=False,
            torso_evidence_sufficient=False,
            person_reliability_reasons=["invalid_person_box"],
            torso_evidence_reasons=["invalid_person_box"],
        )

    clipped = _clip_box(box, width, height)
    person_visible_ratio = _safe_ratio(clipped.area, box.area)
    height_ratio = _safe_ratio(clipped.height, height)
    aspect_ratio = _safe_ratio(box.width, box.height)

    torso = _torso_box(worker, config)
    torso_clipped = _clip_box(torso, width, height)
    torso_visible_ratio = _safe_ratio(torso_clipped.area, torso.area)
    torso_overlap = 0.0
    for other in workers:
        if other.worker_id == worker.worker_id:
            continue
        torso_overlap = max(
            torso_overlap,
            _safe_ratio(other.box.intersection_area(torso), torso.area),
        )

    person_reasons: list[str] = []
    if worker.person.confidence < config.min_person_confidence:
        person_reasons.append("low_person_confidence")
    if height_ratio < config.min_person_height_ratio:
        person_reasons.append("person_too_small")
    if aspect_ratio > config.max_person_aspect_ratio:
        person_reasons.append("merged_or_wide_person_box")
    if person_visible_ratio < config.min_person_visible_ratio:
        person_reasons.append("person_clipped_by_image")

    torso_reasons: list[str] = []
    if torso_visible_ratio < config.min_torso_visible_ratio:
        torso_reasons.append("torso_clipped_by_image")
    if torso_overlap > config.max_torso_person_overlap:
        torso_reasons.append("torso_occluded_by_other_worker")
    if height_ratio < config.min_person_height_ratio:
        torso_reasons.append("person_too_small_for_torso")
    if aspect_ratio > config.max_person_aspect_ratio:
        torso_reasons.append("merged_or_wide_person_box")

    return PersonVisibility(
        person_confidence=float(worker.person.confidence),
        person_height_ratio=height_ratio,
        person_aspect_ratio=aspect_ratio,
        person_visible_ratio=person_visible_ratio,
        torso_visible_ratio=torso_visible_ratio,
        torso_max_person_overlap=torso_overlap,
        person_reliable=not person_reasons,
        torso_evidence_sufficient=not torso_reasons,
        person_reliability_reasons=person_reasons,
        torso_evidence_reasons=torso_reasons,
    )


def _item_from_link(
    link,
    *,
    status: str,
    reason: str,
    explanation: str,
    competing_detection_ids: Sequence[str] = (),
) -> ItemAssessment:
    detection = link.detection
    return ItemAssessment(
        status=status,
        reason=reason,
        explanation=explanation,
        linked_detection_id=link.detection_id,
        linked_detection_confidence=(
            float(detection.confidence) if detection is not None else None
        ),
        linked_association_score=(
            float(link.score) if link.score is not None else None
        ),
        linked_association_status=link.status,
        evidence_detection_id=link.detection_id,
        evidence_detection_confidence=(
            float(detection.confidence) if detection is not None else None
        ),
        evidence_association_score=(
            float(link.score) if link.score is not None else None
        ),
        evidence_bbox=Box.from_detection(detection).to_list() if detection else None,
        competing_detection_ids=list(competing_detection_ids),
    )


def _item_from_evidence_link(
    link,
    *,
    status: str,
    reason: str,
    explanation: str,
    competing_detection_ids: Sequence[str] = (),
) -> ItemAssessment:
    detection = link.detection
    return ItemAssessment(
        status=status,
        reason=reason,
        explanation=explanation,
        evidence_detection_id=link.detection_id,
        evidence_detection_confidence=(
            float(detection.confidence) if detection is not None else None
        ),
        evidence_association_score=(
            float(link.score) if link.score is not None else None
        ),
        evidence_bbox=Box.from_detection(detection).to_list() if detection else None,
        competing_detection_ids=list(competing_detection_ids),
    )


def _competing_vests_near_torso(
    worker: WorkerAssociation,
    result: ImageAssociationResult,
    config: ViolationConfig,
) -> list[str]:
    torso = _torso_box(worker, config)
    competing: list[str] = []
    for record in result.detections:
        if record.detection.class_name != "vest":
            continue
        if record.detection.confidence < config.min_vest_scene_confidence:
            continue
        if record.assigned_worker_id == worker.worker_id:
            continue
        box = record.box
        containment = _safe_ratio(box.intersection_area(torso), box.area)
        vest_center = box.center
        vest_center_inside_torso = (
            torso.x1 <= vest_center[0] <= torso.x2
            and torso.y1 <= vest_center[1] <= torso.y2
        )
        if containment >= config.vest_torso_containment or vest_center_inside_torso:
            competing.append(record.detection_id)
    return competing


def _competing_helmets_near_head(
    worker: WorkerAssociation,
    head_link,
    result: ImageAssociationResult,
    config: ViolationConfig,
) -> list[str]:
    if head_link.detection is None:
        return []
    head_box = Box.from_detection(head_link.detection)
    competing: list[str] = []
    for record in result.detections:
        if record.detection.class_name != "helmet":
            continue
        if record.detection.confidence < config.min_ppe_evidence_confidence:
            continue
        if record.assigned_worker_id == worker.worker_id:
            continue
        if record.box.iou(head_box) >= config.helmet_head_iou:
            competing.append(record.detection_id)
    return competing


def infer_helmet(
    worker: WorkerAssociation,
    result: ImageAssociationResult,
    visibility: PersonVisibility,
    config: ViolationConfig,
) -> ItemAssessment:
    helmet = worker.helmet
    head = worker.head

    if helmet.detection_id is not None and head.detection_id is not None:
        return ItemAssessment(
            status=ITEM_UNCERTAIN,
            reason="helmet_head_conflict",
            explanation=(
                "Both a helmet and an uncovered-head detection are linked to this "
                "worker; the evidence conflicts."
            ),
            linked_detection_id=helmet.detection_id,
            linked_detection_confidence=helmet.detection_confidence,
            linked_association_score=helmet.score,
            linked_association_status=helmet.status,
            evidence_detection_id=helmet.detection_id,
            evidence_detection_confidence=helmet.detection_confidence,
            evidence_association_score=helmet.score,
            evidence_bbox=Box.from_detection(helmet.detection).to_list()
            if helmet.detection
            else None,
        )

    if helmet.status == STATUS_ASSOCIATED:
        if helmet.score is not None and helmet.score < config.min_association_score:
            return _item_from_link(
                helmet,
                status=ITEM_UNCERTAIN,
                reason="low_association_score",
                explanation="Helmet association score is below the review threshold.",
            )
        if (
            helmet.detection_confidence is not None
            and helmet.detection_confidence < config.min_ppe_evidence_confidence
        ):
            return _item_from_link(
                helmet,
                status=ITEM_UNCERTAIN,
                reason="low_ppe_detection_confidence",
                explanation="Helmet detection confidence is below the review threshold.",
            )
        return _item_from_link(
            helmet,
            status=ITEM_PRESENT,
            reason="associated_helmet",
            explanation="An associated helmet detection supports helmet presence.",
        )

    if helmet.status == STATUS_UNCERTAIN:
        return _item_from_link(
            helmet,
            status=ITEM_UNCERTAIN,
            reason=helmet.reason,
            explanation="Helmet association is uncertain, so no violation is issued.",
        )

    if head.status == STATUS_UNCERTAIN:
        return _item_from_evidence_link(
            head,
            status=ITEM_UNCERTAIN,
            reason=head.reason,
            explanation="Uncovered-head association is uncertain, so no violation is issued.",
        )

    if head.status == STATUS_ASSOCIATED:
        if not visibility.person_reliable:
            return _item_from_evidence_link(
                head,
                status=ITEM_UNCERTAIN,
                reason="person_not_reliable",
                explanation=(
                    "Uncovered head is linked, but the person candidate is not reliable "
                    f"({', '.join(visibility.person_reliability_reasons)})."
                ),
            )
        if head.score is not None and head.score < config.min_association_score:
            return _item_from_evidence_link(
                head,
                status=ITEM_UNCERTAIN,
                reason="low_association_score",
                explanation="Uncovered-head association score is below the review threshold.",
            )
        if (
            head.detection_confidence is not None
            and head.detection_confidence < config.min_ppe_evidence_confidence
        ):
            return _item_from_evidence_link(
                head,
                status=ITEM_UNCERTAIN,
                reason="low_ppe_detection_confidence",
                explanation="Uncovered-head detection confidence is below the review threshold.",
            )
        competing = _competing_helmets_near_head(worker, head, result, config)
        if competing:
            return _item_from_evidence_link(
                head,
                status=ITEM_UNCERTAIN,
                reason="unassigned_helmet_near_head",
                explanation=(
                    "An uncovered head is linked, but an unassigned helmet detection "
                    "overlaps the head region; the helmet state is not reliable."
                ),
                competing_detection_ids=competing,
            )
        return _item_from_evidence_link(
            head,
            status=ITEM_POTENTIAL_MISSING,
            reason="associated_uncovered_head",
            explanation=(
                "An uncovered-head detection is associated and no helmet is associated; "
                "this is a potential missing-helmet case, not a confirmation."
            ),
        )

    return ItemAssessment(
        status=ITEM_UNCERTAIN,
        reason="no_helmet_or_head_associated",
        explanation=(
            "Neither a helmet nor an uncovered head is associated; the helmet state "
            "is not observable enough for a decision."
        ),
    )


def infer_vest(
    worker: WorkerAssociation,
    result: ImageAssociationResult,
    visibility: PersonVisibility,
    scene_vest_evidence_count: int,
    scene_head_evidence_count: int,
    config: ViolationConfig,
) -> ItemAssessment:
    vest = worker.vest
    scene_support = (
        scene_vest_evidence_count >= config.min_scene_vest_count
        if config.require_scene_vest_support
        else True
    )
    head_support = (
        scene_head_evidence_count >= config.min_scene_head_count
        if config.require_scene_head_evidence
        else True
    )

    if vest.status == STATUS_ASSOCIATED:
        if vest.score is not None and vest.score < config.min_association_score:
            return _item_from_link(
                vest,
                status=ITEM_UNCERTAIN,
                reason="low_association_score",
                explanation="Vest association score is below the review threshold.",
            )
        if (
            vest.detection_confidence is not None
            and vest.detection_confidence < config.min_ppe_evidence_confidence
        ):
            return _item_from_link(
                vest,
                status=ITEM_UNCERTAIN,
                reason="low_ppe_detection_confidence",
                explanation="Vest detection confidence is below the review threshold.",
            )
        return _item_from_link(
            vest,
            status=ITEM_PRESENT,
            reason="associated_vest",
            explanation="An associated vest detection supports vest presence.",
        )

    if vest.status == STATUS_UNCERTAIN:
        return _item_from_link(
            vest,
            status=ITEM_UNCERTAIN,
            reason=vest.reason,
            explanation="Vest association is uncertain, so no violation is issued.",
        )

    if not visibility.person_reliable:
        return ItemAssessment(
            status=ITEM_UNCERTAIN,
            reason="person_not_reliable",
            explanation=(
                "No vest is associated, but the person candidate is not reliable "
                f"({', '.join(visibility.person_reliability_reasons)})."
            ),
        )

    if not visibility.torso_evidence_sufficient:
        return ItemAssessment(
            status=ITEM_UNCERTAIN,
            reason="insufficient_visible_torso",
            explanation=(
                "No vest is associated, but torso evidence is insufficient "
                f"({', '.join(visibility.torso_evidence_reasons)})."
            ),
        )

    if not scene_support:
        return ItemAssessment(
            status=ITEM_UNCERTAIN,
            reason="no_scene_vest_evidence",
            explanation=(
                "No vest is associated, but the image has no reliable vest-class "
                "detections to establish that missing vests are observable."
            ),
        )

    if not head_support:
        return ItemAssessment(
            status=ITEM_UNCERTAIN,
            reason="no_scene_head_evidence",
            explanation=(
                "No vest is associated, but the image has no reliable helmet or "
                "uncovered-head detections to establish worker-level PPE context."
            ),
        )

    competing = _competing_vests_near_torso(worker, result, config)
    if competing:
        return ItemAssessment(
            status=ITEM_UNCERTAIN,
            reason="unassigned_vest_near_torso",
            explanation=(
                "No vest is linked to this worker, but a vest detection overlaps the "
                "torso region; vest state is ambiguous."
            ),
            competing_detection_ids=competing,
        )

    return ItemAssessment(
        status=ITEM_POTENTIAL_MISSING,
        reason="no_associated_vest_with_visible_torso",
        explanation=(
            "No vest is associated, while the person and torso are sufficiently visible "
            "and the image contains vest-class evidence; this is a potential "
            "missing-vest case, not a confirmation."
        ),
    )


def _overall_assessment(
    helmet: ItemAssessment,
    vest: ItemAssessment,
    visibility: PersonVisibility,
) -> tuple[str, str, list[str]]:
    helmet_potential = helmet.status == ITEM_POTENTIAL_MISSING
    vest_potential = vest.status == ITEM_POTENTIAL_MISSING

    if helmet_potential and vest_potential:
        return (
            OVERALL_MISSING_BOTH,
            "potential_missing_helmet_and_vest",
            [helmet.explanation, vest.explanation],
        )
    if helmet_potential:
        return (
            OVERALL_MISSING_HELMET,
            "potential_missing_helmet",
            [helmet.explanation],
        )
    if vest_potential:
        return (
            OVERALL_MISSING_VEST,
            "potential_missing_vest",
            [vest.explanation],
        )
    if not visibility.person_reliable:
        return (
            OVERALL_UNCERTAIN,
            "person_not_reliable",
            ["No potential violation is issued because the person candidate is not reliable."],
        )
    if helmet.status == ITEM_PRESENT and vest.status == ITEM_PRESENT:
        return (
            OVERALL_COMPLIANT,
            "helmet_and_vest_present",
            [],
        )
    return (
        OVERALL_UNCERTAIN,
        "insufficient_or_conflicting_evidence",
        ["No confident violation or compliance decision is possible from this image."],
    )


def assess_image(
    result: ImageAssociationResult,
    config: ViolationConfig | None = None,
) -> ImageViolationResult:
    config = config or ViolationConfig()
    scene_vest_evidence_count = sum(
        1
        for record in result.detections
        if record.detection.class_name == "vest"
        and record.detection.confidence >= config.min_vest_scene_confidence
    )
    scene_vest_support = (
        scene_vest_evidence_count >= config.min_scene_vest_count
        if config.require_scene_vest_support
        else True
    )
    scene_head_evidence_count = sum(
        1
        for record in result.detections
        if record.detection.class_name in ("helmet", "head")
        and record.detection.confidence >= config.min_ppe_evidence_confidence
    )
    scene_head_support = (
        scene_head_evidence_count >= config.min_scene_head_count
        if config.require_scene_head_evidence
        else True
    )

    assessments: list[WorkerViolationAssessment] = []
    for worker in result.workers:
        visibility = assess_visibility(
            worker,
            result.workers,
            result.width,
            result.height,
            config,
        )
        helmet = infer_helmet(worker, result, visibility, config)
        vest = infer_vest(
            worker,
            result,
            visibility,
            scene_vest_evidence_count,
            scene_head_evidence_count,
            config,
        )
        overall_status, overall_reason, violation_reasons = _overall_assessment(
            helmet, vest, visibility
        )
        assessments.append(
            WorkerViolationAssessment(
                worker_id=worker.worker_id,
                person_detection_id=worker.person_detection_id,
                person_confidence=float(worker.person.confidence),
                person_bbox=worker.box.to_list(),
                helmet=helmet,
                vest=vest,
                overall_status=overall_status,
                overall_reason=overall_reason,
                violation_reasons=violation_reasons,
                visibility=visibility,
                scene_vest_evidence_count=scene_vest_evidence_count,
                scene_vest_support=scene_vest_support,
                scene_head_evidence_count=scene_head_evidence_count,
                scene_head_support=scene_head_support,
                head_detection_id=worker.head.detection_id,
                head_detection_confidence=(
                    float(worker.head.detection.confidence)
                    if worker.head.detection is not None
                    else None
                ),
                head_association_score=(
                    float(worker.head.score) if worker.head.score is not None else None
                ),
                head_association_status=worker.head.status,
                head_bbox=(
                    Box.from_detection(worker.head.detection).to_list()
                    if worker.head.detection is not None
                    else None
                ),
                head_reason=worker.head.reason,
            )
        )

    return ImageViolationResult(
        image_path=result.image_path,
        width=result.width,
        height=result.height,
        workers=assessments,
        scene_vest_evidence_count=scene_vest_evidence_count,
        scene_head_evidence_count=scene_head_evidence_count,
    )


def summary_rows(results: Sequence[ImageViolationResult]) -> list[dict]:
    rows: list[dict] = []
    for result in results:
        status_counts = {
            status: result.count_status(status) for status in OVERALL_STATUSES
        }
        rows.append(
            {
                "image": str(result.image_path),
                "width": result.width,
                "height": result.height,
                "worker_candidates": len(result.workers),
                "scene_vest_evidence_count": result.scene_vest_evidence_count,
                "scene_head_evidence_count": result.scene_head_evidence_count,
                "compliant": status_counts[OVERALL_COMPLIANT],
                "potential_missing_helmet": status_counts[OVERALL_MISSING_HELMET],
                "potential_missing_vest": status_counts[OVERALL_MISSING_VEST],
                "potential_missing_both": status_counts[OVERALL_MISSING_BOTH],
                "uncertain": status_counts[OVERALL_UNCERTAIN],
                "helmet_present": sum(
                    1 for worker in result.workers if worker.helmet.status == ITEM_PRESENT
                ),
                "helmet_uncertain": sum(
                    1 for worker in result.workers if worker.helmet.status == ITEM_UNCERTAIN
                ),
                "vest_present": sum(
                    1 for worker in result.workers if worker.vest.status == ITEM_PRESENT
                ),
                "vest_uncertain": sum(
                    1 for worker in result.workers if worker.vest.status == ITEM_UNCERTAIN
                ),
            }
        )
    return rows


def aggregate_stats(results: Sequence[ImageViolationResult]) -> dict:
    rows = summary_rows(results)
    status_counts = {
        OVERALL_COMPLIANT: sum(row["compliant"] for row in rows),
        OVERALL_MISSING_HELMET: sum(row["potential_missing_helmet"] for row in rows),
        OVERALL_MISSING_VEST: sum(row["potential_missing_vest"] for row in rows),
        OVERALL_MISSING_BOTH: sum(row["potential_missing_both"] for row in rows),
        OVERALL_UNCERTAIN: sum(row["uncertain"] for row in rows),
    }
    return {
        "images": len(results),
        "worker_candidates": sum(row["worker_candidates"] for row in rows),
        "workers_with_potential_violation": (
            status_counts[OVERALL_MISSING_HELMET]
            + status_counts[OVERALL_MISSING_VEST]
            + status_counts[OVERALL_MISSING_BOTH]
        ),
        "workers_compliant": status_counts[OVERALL_COMPLIANT],
        "workers_uncertain": status_counts[OVERALL_UNCERTAIN],
        "status_counts": status_counts,
        "helmet_item_counts": {
            ITEM_PRESENT: sum(row["helmet_present"] for row in rows),
            ITEM_POTENTIAL_MISSING: sum(
                1
                for result in results
                for worker in result.workers
                if worker.helmet.status == ITEM_POTENTIAL_MISSING
            ),
            ITEM_UNCERTAIN: sum(row["helmet_uncertain"] for row in rows),
        },
        "vest_item_counts": {
            ITEM_PRESENT: sum(row["vest_present"] for row in rows),
            ITEM_POTENTIAL_MISSING: sum(
                1
                for result in results
                for worker in result.workers
                if worker.vest.status == ITEM_POTENTIAL_MISSING
            ),
            ITEM_UNCERTAIN: sum(row["vest_uncertain"] for row in rows),
        },
        "images_with_scene_vest_support": sum(
            1 for row in rows if row["scene_vest_evidence_count"] > 0
        ),
        "images_with_scene_head_support": sum(
            1 for row in rows if row["scene_head_evidence_count"] > 0
        ),
    }
