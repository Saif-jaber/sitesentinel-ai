"""Tests for Phase 12 person recovery and duplicate suppression helpers."""

from __future__ import annotations

import unittest

from scripts.phase12_person_recovery import EXPERIMENTS, parse_experiments
from src.detection.pipeline import Detection
from src.experimental.person_recovery import (
    PersonRecoveryConfig,
    deduplicate_person_candidates,
    merge_recovered_persons,
)


def person(
    confidence: float,
    coordinates: tuple[float, float, float, float],
    recovery: bool = False,
) -> Detection:
    return Detection(
        detector="person_coco",
        class_id=0,
        class_name="person",
        confidence=confidence,
        x1=coordinates[0],
        y1=coordinates[1],
        x2=coordinates[2],
        y2=coordinates[3],
        recovery_candidate=recovery,
    )


class TestPhase12ExperimentSelection(unittest.TestCase):
    def test_all_experiments_are_selectable(self):
        selected = parse_experiments("all")
        self.assertEqual([item.name for item in selected], list(EXPERIMENTS))

    def test_untracked_hybrid_is_available(self):
        selected = parse_experiments("hybrid640_tile640_untracked")
        self.assertEqual(len(selected), 1)
        self.assertFalse(selected[0].track_recovery)
        self.assertEqual(selected[0].person_mode, "hybrid")

    def test_unknown_experiment_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_experiments("missing_experiment")


class TestRecoverySerialization(unittest.TestCase):
    def test_recovery_flag_is_serialized(self):
        detection = person(0.3, (10, 10, 30, 50), recovery=True)
        self.assertTrue(detection.to_dict()["recovery_candidate"])

    def test_default_detection_is_not_recovery(self):
        detection = person(0.9, (10, 10, 30, 50))
        self.assertFalse(detection.to_dict().get("recovery_candidate", False))


class TestPersonDeduplication(unittest.TestCase):
    def test_high_iou_keeps_highest_confidence(self):
        first = person(0.9, (10, 10, 60, 110))
        second = person(0.8, (11, 11, 61, 111))
        self.assertEqual(deduplicate_person_candidates([first, second]), [first])

    def test_contained_torso_box_is_suppressed(self):
        body = person(0.8, (100, 100, 160, 300))
        torso = person(0.7, (110, 120, 150, 210))
        self.assertEqual(deduplicate_person_candidates([body, torso]), [body])

    def test_adjacent_workers_are_kept(self):
        first = person(0.9, (10, 10, 60, 110))
        second = person(0.8, (65, 10, 115, 110))
        self.assertEqual(
            deduplicate_person_candidates([first, second]),
            [first, second],
        )

    def test_unrelated_boxes_are_kept(self):
        first = person(0.9, (10, 10, 40, 90))
        second = person(0.8, (200, 200, 240, 300))
        self.assertEqual(
            deduplicate_person_candidates([first, second]),
            [first, second],
        )


class TestMergeRecoveredPersons(unittest.TestCase):
    def test_recovery_that_overlaps_anchor_is_rejected(self):
        anchor = person(0.9, (100, 100, 160, 300))
        recovered = person(0.2, (110, 120, 150, 210))
        merged = merge_recovered_persons(
            [anchor],
            [recovered],
            640,
            360,
        )
        self.assertEqual(merged, [anchor])

    def test_distinct_recovery_is_added_and_marked(self):
        anchor = person(0.9, (10, 10, 60, 110))
        recovered = person(0.2, (300, 100, 320, 160))
        merged = merge_recovered_persons(
            [anchor],
            [recovered],
            640,
            360,
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0], anchor)
        self.assertTrue(merged[1].recovery_candidate)
        self.assertEqual(merged[1].track_id, None)

    def test_duplicate_recoveries_keep_one(self):
        first = person(0.30, (300, 100, 330, 200))
        second = person(0.20, (301, 101, 331, 201))
        merged = merge_recovered_persons([], [first, second], 640, 360)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].confidence, 0.30)
        self.assertTrue(merged[0].recovery_candidate)

    def test_tiny_recovery_is_rejected(self):
        tiny = person(0.30, (300, 100, 303, 104))
        merged = merge_recovered_persons([], [tiny], 640, 360)
        self.assertEqual(merged, [])

    def test_wide_recovery_is_rejected(self):
        wide = person(0.30, (100, 100, 300, 140))
        merged = merge_recovered_persons([], [wide], 640, 360)
        self.assertEqual(merged, [])

    def test_max_recovered_is_respected(self):
        config = PersonRecoveryConfig(max_recovered=1)
        first = person(0.30, (100, 100, 130, 200))
        second = person(0.29, (300, 100, 330, 200))
        merged = merge_recovered_persons([], [first, second], 640, 360, config)
        self.assertEqual(len(merged), 1)

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            PersonRecoveryConfig(duplicate_iou=1.5)
        with self.assertRaises(ValueError):
            PersonRecoveryConfig(max_recovered=0)


if __name__ == "__main__":
    unittest.main()
