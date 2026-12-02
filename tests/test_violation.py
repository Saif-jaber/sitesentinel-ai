from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.association import associate_image, load_association_results
from src.association.matcher import (
    STATUS_NOT_ASSOCIATED,
    DetectionRecord,
    ImageAssociationResult,
    WorkerAssociation,
)
from src.detection import Detection, ImageDetectionResult
from src.violation import (
    ITEM_POTENTIAL_MISSING,
    ITEM_PRESENT,
    ITEM_UNCERTAIN,
    OVERALL_COMPLIANT,
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_UNCERTAIN,
    ViolationConfig,
    assess_image,
    assess_visibility,
    infer_vest,
)


def _det(
    detector: str,
    class_id: int,
    class_name: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float = 0.90,
) -> Detection:
    return Detection(
        detector=detector,
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def _person(x1=100, y1=100, x2=300, y2=500, confidence=0.90) -> Detection:
    return _det("person_coco", 0, "person", x1, y1, x2, y2, confidence)


def _helmet(x1, y1, x2, y2, confidence=0.90) -> Detection:
    return _det("ppe_custom", 0, "helmet", x1, y1, x2, y2, confidence)


def _head(x1, y1, x2, y2, confidence=0.90) -> Detection:
    return _det("ppe_custom", 1, "head", x1, y1, x2, y2, confidence)


def _vest(x1, y1, x2, y2, confidence=0.90) -> Detection:
    return _det("ppe_custom", 2, "vest", x1, y1, x2, y2, confidence)


def _image(*detections: Detection) -> ImageDetectionResult:
    return ImageDetectionResult(
        image_path=Path("synthetic.jpg"),
        width=640,
        height=640,
        detections=list(detections),
    )


def _assess(*detections: Detection, config: ViolationConfig | None = None):
    association = associate_image(_image(*detections))
    return association, assess_image(association, config or ViolationConfig())


class ViolationInferenceTests(unittest.TestCase):
    def test_compliant_worker_has_helmet_and_vest_present(self) -> None:
        association, result = _assess(
            _person(),
            _helmet(185, 80, 215, 110),
            _vest(150, 250, 250, 400),
        )
        worker = result.workers[0]
        self.assertEqual(association.workers[0].helmet.status, "associated")
        self.assertEqual(association.workers[0].vest.status, "associated")
        self.assertEqual(worker.helmet.status, ITEM_PRESENT)
        self.assertEqual(worker.vest.status, ITEM_PRESENT)
        self.assertEqual(worker.overall_status, OVERALL_COMPLIANT)

    def test_uncovered_head_is_potential_missing_helmet(self) -> None:
        _, result = _assess(
            _person(),
            _head(190, 115, 210, 140),
        )
        worker = result.workers[0]
        self.assertEqual(worker.helmet.status, ITEM_POTENTIAL_MISSING)
        self.assertEqual(worker.helmet.reason, "associated_uncovered_head")
        self.assertEqual(worker.vest.status, ITEM_UNCERTAIN)
        self.assertEqual(worker.overall_status, OVERALL_MISSING_HELMET)

    def test_visible_torso_without_vest_is_potential_missing_vest(self) -> None:
        _, result = _assess(
            _person(),
            _helmet(185, 80, 215, 110),
            _vest(500, 250, 600, 400),
        )
        worker = result.workers[0]
        self.assertEqual(worker.helmet.status, ITEM_PRESENT)
        self.assertEqual(worker.vest.status, ITEM_POTENTIAL_MISSING)
        self.assertEqual(
            worker.vest.reason, "no_associated_vest_with_visible_torso"
        )
        self.assertEqual(worker.overall_status, OVERALL_MISSING_VEST)
        self.assertEqual(worker.scene_vest_evidence_count, 1)
        self.assertEqual(worker.scene_head_evidence_count, 1)

    def test_uncovered_head_and_missing_vest_is_both(self) -> None:
        _, result = _assess(
            _person(),
            _head(190, 115, 210, 140),
            _vest(500, 250, 600, 400),
        )
        worker = result.workers[0]
        self.assertEqual(worker.helmet.status, ITEM_POTENTIAL_MISSING)
        self.assertEqual(worker.vest.status, ITEM_POTENTIAL_MISSING)
        self.assertEqual(worker.overall_status, OVERALL_MISSING_BOTH)

    def test_conflicting_helmet_and_head_is_uncertain(self) -> None:
        _, result = _assess(
            _person(),
            _helmet(185, 80, 215, 110),
            _head(190, 115, 210, 140),
        )
        worker = result.workers[0]
        self.assertEqual(worker.helmet.status, ITEM_UNCERTAIN)
        self.assertEqual(worker.helmet.reason, "helmet_head_conflict")
        self.assertEqual(worker.overall_status, OVERALL_UNCERTAIN)

    def test_vest_requires_scene_head_evidence_by_default(self) -> None:
        _, result = _assess(
            _person(),
            _vest(500, 250, 600, 400),
        )
        worker = result.workers[0]
        self.assertEqual(worker.helmet.status, ITEM_UNCERTAIN)
        self.assertEqual(worker.vest.status, ITEM_UNCERTAIN)
        self.assertEqual(worker.vest.reason, "no_scene_head_evidence")
        self.assertFalse(worker.scene_head_support)
        self.assertEqual(worker.overall_status, OVERALL_UNCERTAIN)

    def test_scene_head_gate_can_be_disabled(self) -> None:
        config = ViolationConfig(require_scene_head_evidence=False)
        _, result = _assess(
            _person(),
            _vest(500, 250, 600, 400),
            config=config,
        )
        worker = result.workers[0]
        self.assertEqual(worker.vest.status, ITEM_POTENTIAL_MISSING)
        self.assertEqual(worker.overall_status, OVERALL_MISSING_VEST)

    def test_vest_requires_scene_vest_support(self) -> None:
        _, result = _assess(
            _person(),
            _helmet(185, 80, 215, 110),
        )
        worker = result.workers[0]
        self.assertEqual(worker.vest.status, ITEM_UNCERTAIN)
        self.assertEqual(worker.vest.reason, "no_scene_vest_evidence")
        self.assertEqual(worker.overall_status, OVERALL_UNCERTAIN)

    def test_occluded_torso_makes_vest_uncertain(self) -> None:
        _, result = _assess(
            _person(100, 100, 300, 500),
            _person(220, 100, 420, 500),
            _helmet(185, 80, 215, 110),
            _vest(500, 250, 600, 400),
        )
        worker = result.workers[0]
        self.assertTrue(worker.visibility.person_reliable)
        self.assertFalse(worker.visibility.torso_evidence_sufficient)
        self.assertIn(
            "torso_occluded_by_other_worker",
            worker.visibility.torso_evidence_reasons,
        )
        self.assertEqual(worker.vest.status, ITEM_UNCERTAIN)
        self.assertEqual(worker.vest.reason, "insufficient_visible_torso")

    def test_competing_vest_overlapping_torso_is_uncertain(self) -> None:
        config = ViolationConfig()
        person = _person()
        worker = WorkerAssociation(
            worker_id="W001",
            person_detection_id="P001",
            person=person,
        )
        result = ImageAssociationResult(
            image_path=Path("synthetic.jpg"),
            width=640,
            height=640,
            persons=[],
            duplicates=[],
            workers=[worker],
            detections=[
                DetectionRecord(
                    detection_id="D002",
                    detection=_vest(150, 250, 250, 400),
                    assigned_worker_id="W002",
                    status=STATUS_NOT_ASSOCIATED,
                    reason="assigned_to_other_worker",
                )
            ],
        )
        visibility = assess_visibility(worker, [worker], 640, 640, config)
        item = infer_vest(
            worker,
            result,
            visibility,
            scene_vest_evidence_count=1,
            scene_head_evidence_count=1,
            config=config,
        )
        self.assertEqual(item.status, ITEM_UNCERTAIN)
        self.assertEqual(item.reason, "unassigned_vest_near_torso")
        self.assertEqual(item.competing_detection_ids, ["D002"])

    def test_config_rejects_invalid_scene_head_settings(self) -> None:
        with self.assertRaises(ValueError):
            ViolationConfig(min_scene_head_count=-1)
        with self.assertRaises(ValueError):
            ViolationConfig(require_scene_head_evidence="yes")


class LoaderTests(unittest.TestCase):
    def test_load_association_results_reconstructs_worker(self) -> None:
        payload = {
            "metadata": {"phase": "4 - association"},
            "images": [
                {
                    "image": "synthetic.jpg",
                    "width": 640,
                    "height": 640,
                    "person_detections": [
                        {
                            "person_detection_id": "P001",
                            "person_confidence": 0.91,
                            "bbox": [100, 100, 300, 500],
                        }
                    ],
                    "duplicate_persons": [],
                    "workers": [
                        {
                            "worker_id": "W001",
                            "person_detection_id": "P001",
                            "person_confidence": 0.91,
                            "person_bbox": [100, 100, 300, 500],
                            "helmet": {
                                "association_status": "not_associated",
                                "reason": "no_candidate",
                            },
                            "head": {
                                "association_status": "not_associated",
                                "reason": "no_candidate",
                            },
                            "vest": {
                                "association_status": "not_associated",
                                "reason": "no_candidate",
                            },
                        }
                    ],
                    "ppe_detections": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "associations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            metadata, results = load_association_results(path)
        self.assertEqual(metadata["phase"], "4 - association")
        self.assertEqual(len(results), 1)
        worker = results[0].workers[0]
        self.assertEqual(worker.worker_id, "W001")
        self.assertEqual(worker.person_detection_id, "P001")
        self.assertEqual(worker.person.confidence, 0.91)
        self.assertEqual(worker.box.to_list(), [100.0, 100.0, 300.0, 500.0])


if __name__ == "__main__":
    unittest.main()
