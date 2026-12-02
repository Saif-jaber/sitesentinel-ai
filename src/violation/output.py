"""Structured output writers for Phase 5 violation inference."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from src.violation.inference import (
    ImageViolationResult,
    ViolationConfig,
    aggregate_stats,
    summary_rows,
)
from src.violation.visualization import save_violation_images


def _round_or_empty(value: float | None) -> float | str:
    return round(float(value), 6) if value is not None else ""


def _item_columns(prefix: str, item) -> dict:
    return {
        f"{prefix}_status": item.status,
        f"{prefix}_reason": item.reason,
        f"{prefix}_explanation": item.explanation,
        f"{prefix}_linked_detection_id": item.linked_detection_id or "",
        f"{prefix}_linked_detection_confidence": _round_or_empty(
            item.linked_detection_confidence
        ),
        f"{prefix}_linked_association_score": _round_or_empty(
            item.linked_association_score
        ),
        f"{prefix}_linked_association_status": item.linked_association_status or "",
        f"{prefix}_evidence_detection_id": item.evidence_detection_id or "",
        f"{prefix}_evidence_detection_confidence": _round_or_empty(
            item.evidence_detection_confidence
        ),
        f"{prefix}_evidence_association_score": _round_or_empty(
            item.evidence_association_score
        ),
        f"{prefix}_competing_detection_ids": ";".join(item.competing_detection_ids),
    }


def _head_columns(worker) -> dict:
    if worker.head_bbox is None:
        x1 = y1 = x2 = y2 = ""
    else:
        x1, y1, x2, y2 = worker.head_bbox
    return {
        "head_detection_id": worker.head_detection_id or "",
        "head_detection_confidence": _round_or_empty(
            worker.head_detection_confidence
        ),
        "head_association_score": _round_or_empty(worker.head_association_score),
        "head_association_status": worker.head_association_status or "",
        "head_reason": worker.head_reason,
        "head_x1": x1,
        "head_y1": y1,
        "head_x2": x2,
        "head_y2": y2,
    }


def write_violation_outputs(
    results: Sequence[ImageViolationResult],
    errors: Sequence[tuple[str, str]],
    violation_config: ViolationConfig,
    source_metadata: dict,
    source_path: Path,
    output_dir: Path,
    save_side_by_side: bool = True,
) -> dict:
    """Write annotated images, worker decisions, summaries, and metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = save_violation_images(
        list(results),
        output_dir,
        save_side_by_side=save_side_by_side,
    )
    stats = aggregate_stats(results)
    metadata = {
        "phase": "5 - worker-level safety violation inference",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_associations": str(source_path),
        "source_phase4": {
            "phase": source_metadata.get("phase"),
            "created_utc": source_metadata.get("created_utc"),
            "device": source_metadata.get("device"),
            "detection_config": source_metadata.get("detection_config"),
            "association_config": source_metadata.get("association_config"),
            "models": source_metadata.get("models"),
        },
        "notes": [
            "Worker IDs are person-detection candidates, not identity-confirmed workers.",
            "COMPLIANT means no potential violation was observed in this image; it is not an absolute safety claim.",
            "UNCERTAIN is not a violation and must not be treated as one.",
            "The PPE model has no NoVest class; missing-vest cases are inferred from geometry, visibility, and scene-level vest evidence.",
            "By default, a potential missing-vest decision also requires scene-level helmet or uncovered-head evidence; otherwise the vest status is UNCERTAIN.",
            "Decisions are image-level and have no calibrated violation probability.",
        ],
        "violation_config": asdict(violation_config),
        "totals": stats,
        "errors": [{"path": path, "error": message} for path, message in errors],
    }

    summary = summary_rows(results)
    for row in summary:
        outputs = image_paths.get(row["image"], {})
        row["annotated"] = outputs.get("annotated", "")
        row["side_by_side"] = outputs.get("side_by_side", "")

    payload_images: list[dict] = []
    for result in results:
        payload = result.to_dict()
        payload["outputs"] = image_paths.get(str(result.image_path), {})
        payload_images.append(payload)
    with open(output_dir / "violations.json", "w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "images": payload_images}, handle, indent=2)
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    worker_fields = [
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
        "helmet_status",
        "helmet_reason",
        "helmet_explanation",
        "helmet_linked_detection_id",
        "helmet_linked_detection_confidence",
        "helmet_linked_association_score",
        "helmet_linked_association_status",
        "helmet_evidence_detection_id",
        "helmet_evidence_detection_confidence",
        "helmet_evidence_association_score",
        "helmet_competing_detection_ids",
        "head_detection_id",
        "head_detection_confidence",
        "head_association_score",
        "head_association_status",
        "head_reason",
        "head_x1",
        "head_y1",
        "head_x2",
        "head_y2",
        "vest_status",
        "vest_reason",
        "vest_explanation",
        "vest_linked_detection_id",
        "vest_linked_detection_confidence",
        "vest_linked_association_score",
        "vest_linked_association_status",
        "vest_evidence_detection_id",
        "vest_evidence_detection_confidence",
        "vest_evidence_association_score",
        "vest_competing_detection_ids",
        "overall_status",
        "overall_reason",
        "violation_reasons",
        "relevant_ppe_detection_ids",
        "person_reliable",
        "person_reliability_reasons",
        "torso_evidence_sufficient",
        "torso_evidence_reasons",
        "person_height_ratio",
        "person_aspect_ratio",
        "person_visible_ratio",
        "torso_visible_ratio",
        "torso_max_person_overlap",
        "scene_vest_evidence_count",
        "scene_vest_support",
        "scene_head_evidence_count",
        "scene_head_support",
    ]
    with open(output_dir / "violations.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=worker_fields)
        writer.writeheader()
        for result in results:
            for worker in result.workers:
                x1, y1, x2, y2 = worker.person_bbox
                row = {
                    "image": str(result.image_path),
                    "worker_id": worker.worker_id,
                    "worker_candidate": True,
                    "identity_confirmed": False,
                    "person_detection_id": worker.person_detection_id,
                    "person_confidence": round(float(worker.person_confidence), 6),
                    "person_x1": x1,
                    "person_y1": y1,
                    "person_x2": x2,
                    "person_y2": y2,
                    "overall_status": worker.overall_status,
                    "overall_reason": worker.overall_reason,
                    "violation_reasons": " | ".join(worker.violation_reasons),
                    "relevant_ppe_detection_ids": ";".join(
                        worker.relevant_ppe_detection_ids
                    ),
                    "person_reliable": worker.visibility.person_reliable,
                    "person_reliability_reasons": ";".join(
                        worker.visibility.person_reliability_reasons
                    ),
                    "torso_evidence_sufficient": (
                        worker.visibility.torso_evidence_sufficient
                    ),
                    "torso_evidence_reasons": ";".join(
                        worker.visibility.torso_evidence_reasons
                    ),
                    "person_height_ratio": round(
                        float(worker.visibility.person_height_ratio), 6
                    ),
                    "person_aspect_ratio": round(
                        float(worker.visibility.person_aspect_ratio), 6
                    ),
                    "person_visible_ratio": round(
                        float(worker.visibility.person_visible_ratio), 6
                    ),
                    "torso_visible_ratio": round(
                        float(worker.visibility.torso_visible_ratio), 6
                    ),
                    "torso_max_person_overlap": round(
                        float(worker.visibility.torso_max_person_overlap), 6
                    ),
                    "scene_vest_evidence_count": worker.scene_vest_evidence_count,
                    "scene_vest_support": worker.scene_vest_support,
                    "scene_head_evidence_count": worker.scene_head_evidence_count,
                    "scene_head_support": worker.scene_head_support,
                }
                row.update(_item_columns("helmet", worker.helmet))
                row.update(_head_columns(worker))
                row.update(_item_columns("vest", worker.vest))
                writer.writerow(row)

    summary_fields = [
        "image",
        "width",
        "height",
        "worker_candidates",
        "scene_vest_evidence_count",
        "scene_head_evidence_count",
        "compliant",
        "potential_missing_helmet",
        "potential_missing_vest",
        "potential_missing_both",
        "uncertain",
        "helmet_present",
        "helmet_uncertain",
        "vest_present",
        "vest_uncertain",
        "annotated",
        "side_by_side",
    ]
    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    return metadata
