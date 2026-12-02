"""Load Phase 4 association JSON into reusable association dataclasses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.detection import Detection

from .matcher import (
    STATUS_NOT_ASSOCIATED,
    AssociationLink,
    DetectionRecord,
    DuplicatePerson,
    ImageAssociationResult,
    PersonRecord,
    WorkerAssociation,
)

PPE_CLASS_IDS = {"helmet": 0, "head": 1, "vest": 2}


def _bbox(value: Any, context: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"Invalid bbox for {context}: {value!r}")
    return tuple(float(item) for item in value)


def _make_detection(
    *,
    detector: str,
    class_id: int,
    class_name: str,
    confidence: float,
    bbox: Any,
    context: str,
) -> Detection:
    x1, y1, x2, y2 = _bbox(bbox, context)
    return Detection(
        detector=detector,
        class_id=class_id,
        class_name=class_name,
        confidence=float(confidence),
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def _make_link(payload: dict, class_name: str, context: str) -> AssociationLink:
    detection_id = payload.get("detection_id")
    status = str(payload.get("association_status") or STATUS_NOT_ASSOCIATED)
    reason = str(payload.get("reason") or "unknown")
    score = payload.get("association_score")
    if detection_id is None:
        return AssociationLink(status=status, reason=reason)
    if score is None:
        raise ValueError(f"Missing association score for {context} {detection_id}")
    confidence = payload.get("detection_confidence")
    if confidence is None:
        raise ValueError(f"Missing detection confidence for {context} {detection_id}")
    return AssociationLink(
        detection_id=str(detection_id),
        detection=_make_detection(
            detector="ppe_custom",
            class_id=PPE_CLASS_IDS[class_name],
            class_name=class_name,
            confidence=float(confidence),
            bbox=payload.get("bbox"),
            context=f"{context} {detection_id}",
        ),
        score=float(score),
        status=status,
        reason=reason,
    )


def _make_worker(payload: dict, context: str) -> WorkerAssociation:
    worker = WorkerAssociation(
        worker_id=str(payload["worker_id"]),
        person_detection_id=str(payload["person_detection_id"]),
        person=_make_detection(
            detector="person_coco",
            class_id=0,
            class_name="person",
            confidence=float(payload["person_confidence"]),
            bbox=payload.get("person_bbox"),
            context=f"{context} person",
        ),
    )
    worker.helmet = _make_link(payload.get("helmet", {}), "helmet", context)
    worker.head = _make_link(payload.get("head", {}), "head", context)
    worker.vest = _make_link(payload.get("vest", {}), "vest", context)
    return worker


def _make_person(payload: dict, context: str) -> PersonRecord:
    return PersonRecord(
        person_detection_id=str(payload["person_detection_id"]),
        detection=_make_detection(
            detector="person_coco",
            class_id=0,
            class_name="person",
            confidence=float(payload["person_confidence"]),
            bbox=payload.get("bbox"),
            context=f"{context} person",
        ),
        worker_id=payload.get("worker_id"),
        duplicate_of_person_detection_id=payload.get("duplicate_of_person_detection_id"),
        duplicate_of_worker_id=payload.get("duplicate_of_worker_id"),
        duplicate_reason=payload.get("duplicate_reason"),
    )


def _make_duplicate(payload: dict, context: str) -> DuplicatePerson:
    return DuplicatePerson(
        person_detection_id=str(payload["person_detection_id"]),
        duplicate_of_person_detection_id=str(payload["duplicate_of_person_detection_id"]),
        duplicate_of_worker_id=str(payload.get("duplicate_of_worker_id") or ""),
        person_confidence=float(payload["person_confidence"]),
        bbox=list(_bbox(payload.get("bbox"), context)),
        reason=str(payload.get("reason") or "person_duplicate"),
    )


def _make_detection_record(payload: dict, context: str) -> DetectionRecord:
    class_name = str(payload["class_name"])
    if class_name not in PPE_CLASS_IDS:
        raise ValueError(f"Unknown PPE class '{class_name}' in {context}")
    return DetectionRecord(
        detection_id=str(payload["detection_id"]),
        detection=_make_detection(
            detector="ppe_custom",
            class_id=PPE_CLASS_IDS[class_name],
            class_name=class_name,
            confidence=float(payload["confidence"]),
            bbox=payload.get("bbox"),
            context=f"{context} {payload['detection_id']}",
        ),
        assigned_worker_id=payload.get("assigned_worker_id"),
        association_score=payload.get("association_score"),
        status=str(payload.get("association_status") or STATUS_NOT_ASSOCIATED),
        reason=str(payload.get("reason") or "unknown"),
    )


def load_association_results(
    path: str | Path,
) -> tuple[dict, list[ImageAssociationResult]]:
    """Read a Phase 4 associations.json payload into dataclasses."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    results: list[ImageAssociationResult] = []
    for index, image_payload in enumerate(payload.get("images", []), 1):
        context = str(image_payload.get("image") or f"image {index}")
        results.append(
            ImageAssociationResult(
                image_path=Path(image_payload["image"]),
                width=int(image_payload["width"]),
                height=int(image_payload["height"]),
                persons=[
                    _make_person(item, context)
                    for item in image_payload.get("person_detections", [])
                ],
                duplicates=[
                    _make_duplicate(item, context)
                    for item in image_payload.get("duplicate_persons", [])
                ],
                workers=[
                    _make_worker(item, context)
                    for item in image_payload.get("workers", [])
                ],
                detections=[
                    _make_detection_record(item, context)
                    for item in image_payload.get("ppe_detections", [])
                ],
            )
        )
    return metadata, results
