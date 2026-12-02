"""Structured output writers for Phase 4 association results."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from src.association.matcher import (
    AssociationConfig,
    AssociationLink,
    ImageAssociationResult,
    aggregate_stats,
    summary_rows,
)
from src.association.visualization import save_association_images
from src.detection import DetectionConfig


def _detection_config_dict(config: DetectionConfig) -> dict:
    return {
        "person_model": str(config.person_model),
        "ppe_model": str(config.ppe_model),
        "person_conf": config.person_conf,
        "ppe_conf": config.ppe_conf,
        "person_iou": config.person_iou,
        "ppe_iou": config.ppe_iou,
        "imgsz": config.imgsz,
        "person_imgsz": config.person_imgsz,
        "ppe_imgsz": config.ppe_imgsz,
        "batch_size": config.batch_size,
    }


def _link_columns(prefix: str, link: AssociationLink) -> dict:
    return {
        f"{prefix}_detection_id": link.detection_id or "",
        f"{prefix}_detection_confidence": (
            round(float(link.detection_confidence), 6)
            if link.detection_confidence is not None
            else ""
        ),
        f"{prefix}_association_score": (
            round(float(link.score), 6) if link.score is not None else ""
        ),
        f"{prefix}_status": link.status,
        f"{prefix}_reason": link.reason,
    }


def write_association_outputs(
    results: Sequence[ImageAssociationResult],
    errors: Sequence[tuple[str, str]],
    detection_config: DetectionConfig,
    association_config: AssociationConfig,
    device: str,
    output_dir: Path,
    save_side_by_side: bool = True,
) -> dict:
    """Write annotated images, CSV files, JSON payloads, and run metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = save_association_images(
        list(results),
        output_dir,
        save_side_by_side=save_side_by_side,
    )
    stats = aggregate_stats(results)
    metadata = {
        "phase": "4 - worker-to-PPE spatial association",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "notes": [
            "Worker IDs are person-detection candidates, not identity-confirmed workers.",
            "Association is geometric and does not infer missing PPE or violations.",
        ],
        "detection_config": _detection_config_dict(detection_config),
        "association_config": asdict(association_config),
        "models": {
            "person": {
                "path": str(detection_config.person_model),
                "task": "detect",
                "classes_used": {"0": "person"},
                "source": "pretrained COCO YOLO",
            },
            "ppe": {
                "path": str(detection_config.ppe_model),
                "task": "detect",
                "classes_used": {"0": "helmet", "1": "head", "2": "vest"},
                "source": "custom SiteSentinel checkpoint",
            },
        },
        "totals": stats,
        "errors": [{"path": path, "error": message} for path, message in errors],
    }

    payload_images: list[dict] = []
    for result in results:
        image_payload = result.to_dict()
        image_payload["outputs"] = image_paths.get(str(result.image_path), {})
        payload_images.append(image_payload)
    with open(output_dir / "associations.json", "w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "images": payload_images}, handle, indent=2)
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    association_fields = [
        "image",
        "worker_id",
        "worker_candidate",
        "identity_confirmed",
        "person_detection_id",
        "person_confidence",
        "person_x1",
        "person_y1",
        "person_x2",
        "person_y2",
        "helmet_detection_id",
        "helmet_detection_confidence",
        "helmet_association_score",
        "helmet_status",
        "helmet_reason",
        "head_detection_id",
        "head_detection_confidence",
        "head_association_score",
        "head_status",
        "head_reason",
        "vest_detection_id",
        "vest_detection_confidence",
        "vest_association_score",
        "vest_status",
        "vest_reason",
        "overall_status",
        "overall_score",
    ]
    with open(output_dir / "associations.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=association_fields)
        writer.writeheader()
        for result in results:
            for worker in result.workers:
                person_box = worker.box
                row = {
                    "image": str(result.image_path),
                    "worker_id": worker.worker_id,
                    "worker_candidate": True,
                    "identity_confirmed": False,
                    "person_detection_id": worker.person_detection_id,
                    "person_confidence": round(float(worker.person.confidence), 6),
                    "person_x1": round(person_box.x1, 2),
                    "person_y1": round(person_box.y1, 2),
                    "person_x2": round(person_box.x2, 2),
                    "person_y2": round(person_box.y2, 2),
                    "overall_status": worker.overall_status,
                    "overall_score": (
                        round(float(worker.overall_score), 6)
                        if worker.overall_score is not None
                        else ""
                    ),
                }
                row.update(_link_columns("helmet", worker.helmet))
                row.update(_link_columns("head", worker.head))
                row.update(_link_columns("vest", worker.vest))
                writer.writerow(row)

    detection_fields = [
        "image",
        "detection_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "assigned_worker_id",
        "association_score",
        "status",
        "reason",
    ]
    with open(output_dir / "detections.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=detection_fields)
        writer.writeheader()
        for result in results:
            for record in result.detections:
                box = record.box
                writer.writerow(
                    {
                        "image": str(result.image_path),
                        "detection_id": record.detection_id,
                        "class_name": record.detection.class_name,
                        "confidence": round(float(record.detection.confidence), 6),
                        "x1": round(box.x1, 2),
                        "y1": round(box.y1, 2),
                        "x2": round(box.x2, 2),
                        "y2": round(box.y2, 2),
                        "assigned_worker_id": record.assigned_worker_id or "",
                        "association_score": (
                            round(float(record.association_score), 6)
                            if record.association_score is not None
                            else ""
                        ),
                        "status": record.status,
                        "reason": record.reason,
                    }
                )

    duplicate_fields = [
        "image",
        "person_detection_id",
        "duplicate_of_person_detection_id",
        "duplicate_of_worker_id",
        "person_confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "reason",
    ]
    with open(output_dir / "person_duplicates.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=duplicate_fields)
        writer.writeheader()
        for result in results:
            for duplicate in result.duplicates:
                x1, y1, x2, y2 = duplicate.bbox
                writer.writerow(
                    {
                        "image": str(result.image_path),
                        "person_detection_id": duplicate.person_detection_id,
                        "duplicate_of_person_detection_id": duplicate.duplicate_of_person_detection_id,
                        "duplicate_of_worker_id": duplicate.duplicate_of_worker_id,
                        "person_confidence": round(float(duplicate.person_confidence), 6),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "reason": duplicate.reason,
                    }
                )

    summary = summary_rows(results)
    for row in summary:
        outputs = image_paths.get(row["image"], {})
        row["annotated"] = outputs.get("annotated", "")
        row["side_by_side"] = outputs.get("side_by_side", "")
    summary_fields = [
        "image",
        "width",
        "height",
        "person_detections",
        "duplicate_persons",
        "workers",
        "helmet_detections",
        "helmet_assigned_detections",
        "helmet_unassigned_detections",
        "helmet_associated_links",
        "helmet_uncertain_links",
        "helmet_workers_without_link",
        "head_detections",
        "head_assigned_detections",
        "head_unassigned_detections",
        "head_associated_links",
        "head_uncertain_links",
        "head_workers_without_link",
        "vest_detections",
        "vest_assigned_detections",
        "vest_unassigned_detections",
        "vest_associated_links",
        "vest_uncertain_links",
        "vest_workers_without_link",
        "workers_with_any_link",
        "workers_fully_associated",
        "workers_with_uncertainty",
        "workers_not_associated",
        "annotated",
        "side_by_side",
    ]
    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    return metadata


def read_association_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
