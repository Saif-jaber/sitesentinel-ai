from __future__ import annotations

import unittest
from pathlib import Path

from src.association import (
    STATUS_ASSOCIATED,
    STATUS_NOT_ASSOCIATED,
    STATUS_UNCERTAIN,
    AssociationConfig,
    associate_image,
    score_candidate,
)
from src.detection import Detection, ImageDetectionResult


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


class AssociationTests(unittest.TestCase):
    def test_duplicate_person_is_excluded(self) -> None:
        result = associate_image(
            _image(
                _person(100, 100, 300, 500, 0.95),
                _person(103, 102, 298, 498, 0.70),
            )
        )
        self.assertEqual(len(result.persons), 2)
        self.assertEqual(len(result.duplicates), 1)
        self.assertEqual(len(result.workers), 1)
        self.assertEqual(result.duplicates[0].duplicate_of_worker_id, "W001")

    def test_helmet_and_head_on_same_worker_are_uncertain(self) -> None:
        result = associate_image(
            _image(
                _person(),
                _helmet(185, 85, 215, 115),
                _head(190, 115, 210, 140),
            )
        )
        worker = result.workers[0]
        self.assertEqual(worker.helmet.status, STATUS_UNCERTAIN)
        self.assertEqual(worker.head.status, STATUS_UNCERTAIN)
        self.assertEqual(worker.helmet.reason, "worker_has_both_helmet_and_head")
        self.assertEqual(worker.overall_status, STATUS_UNCERTAIN)

    def test_helmet_is_linked_to_nearest_worker_once(self) -> None:
        result = associate_image(
            _image(
                _person(100, 100, 300, 500),
                _person(600, 100, 800, 500),
                _helmet(185, 80, 215, 110),
            )
        )
        assigned = [record for record in result.detections if record.assigned_worker_id]
        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0].assigned_worker_id, "W001")
        self.assertEqual(result.workers[0].helmet.status, STATUS_ASSOCIATED)
        self.assertEqual(result.workers[1].helmet.status, STATUS_NOT_ASSOCIATED)

    def test_vest_is_linked_in_torso_region(self) -> None:
        result = associate_image(
            _image(
                _person(),
                _vest(150, 250, 250, 400),
            )
        )
        self.assertEqual(result.workers[0].vest.status, STATUS_ASSOCIATED)
        self.assertEqual(result.detections[0].assigned_worker_id, "W001")

    def test_head_below_person_midpoint_is_rejected(self) -> None:
        person = _person()
        head = _head(190, 350, 210, 390)
        self.assertIsNone(score_candidate(person, head, AssociationConfig()))

    def test_config_rejects_invalid_scores(self) -> None:
        with self.assertRaises(ValueError):
            AssociationConfig(uncertain_score=0.70, accept_score=0.60)
        with self.assertRaises(ValueError):
            AssociationConfig(accept_score=1.20)
        with self.assertRaises(ValueError):
            AssociationConfig(iou_saturation=0.0)

    def test_same_class_overlapping_ppe_is_uncertain(self) -> None:
        result = associate_image(
            _image(
                _person(100, 100, 300, 500),
                _person(200, 100, 400, 500),
                _helmet(220, 80, 250, 110),
                _helmet(222, 80, 252, 110),
            )
        )
        self.assertEqual(result.workers[0].helmet.status, STATUS_UNCERTAIN)
        self.assertEqual(result.workers[1].helmet.status, STATUS_UNCERTAIN)
        self.assertEqual(result.workers[0].helmet.reason, "same_class_duplicate")
        self.assertEqual(result.detections[0].reason, "same_class_duplicate")

    def test_worker_output_is_marked_as_candidate(self) -> None:
        result = associate_image(_image(_person()))
        payload = result.workers[0].to_dict()
        self.assertTrue(payload["worker_candidate"])
        self.assertFalse(payload["identity_confirmed"])

    def test_ambiguous_detection_is_uncertain(self) -> None:
        result = associate_image(
            _image(
                _person(100, 100, 300, 500),
                _person(200, 100, 400, 500),
                _helmet(240, 80, 260, 110),
            )
        )
        assigned = [record for record in result.detections if record.assigned_worker_id]
        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0].status, STATUS_UNCERTAIN)
        self.assertEqual(assigned[0].reason, "ambiguous_between_workers")


if __name__ == "__main__":
    unittest.main()
