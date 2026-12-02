"""Tests for the experimental PPE-anchored partial-worker recovery."""

from __future__ import annotations

import unittest

from src.detection.pipeline import Detection
from src.experimental.partial_recovery import (
    PartialRecoveryConfig,
    recover_partial_workers,
)


def detection(
    class_name: str,
    confidence: float,
    coordinates: tuple[float, float, float, float],
    detector: str = "ppe_custom",
) -> Detection:
    return Detection(
        detector=detector,
        class_id=0,
        class_name=class_name,
        confidence=confidence,
        x1=coordinates[0],
        y1=coordinates[1],
        x2=coordinates[2],
        y2=coordinates[3],
    )


def helmet(confidence: float = 0.62) -> Detection:
    return detection("helmet", confidence, (118.0, 179.0, 132.0, 194.0))


def vest(confidence: float = 0.27) -> Detection:
    return detection("vest", confidence, (112.0, 196.0, 145.0, 220.0))


class TestPartialRecovery(unittest.TestCase):
    def test_plausible_pair_creates_low_confidence_candidate(self):
        candidates = recover_partial_workers(
            persons=[],
            ppe_detections=[helmet(), vest()],
            width=640,
            height=360,
        )
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertTrue(candidate.partial_candidate)
        self.assertEqual(candidate.detector, "person_coco")
        self.assertEqual(candidate.class_name, "person")
        self.assertIsNone(candidate.track_id)
        self.assertLess(candidate.confidence, 0.35)
        self.assertAlmostEqual(candidate.confidence, 0.30)
        self.assertGreater(candidate.height, 30)
        self.assertLess(candidate.y1, 179)
        self.assertGreater(candidate.y2, 220)

    def test_partial_flag_is_serialized_only_when_set(self):
        candidate = recover_partial_workers([], [helmet(), vest()], 640, 360)[0]
        self.assertTrue(candidate.to_dict()["partial_candidate"])
        self.assertNotIn("partial_candidate", helmet().to_dict())

    def test_overlapping_person_suppresses_candidate(self):
        person = detection(
            "person",
            0.80,
            (110.0, 170.0, 150.0, 240.0),
            detector="person_coco",
        )
        candidates = recover_partial_workers([person], [helmet(), vest()], 640, 360)
        self.assertEqual(candidates, [])

    def test_low_confidence_helmet_is_rejected(self):
        candidates = recover_partial_workers(
            [], [helmet(0.49), vest()], 640, 360
        )
        self.assertEqual(candidates, [])

    def test_low_confidence_vest_is_rejected(self):
        candidates = recover_partial_workers(
            [], [helmet(), vest(0.24)], 640, 360
        )
        self.assertEqual(candidates, [])

    def test_horizontally_misaligned_pair_is_rejected(self):
        far_helmet = detection("helmet", 0.62, (300.0, 179.0, 314.0, 194.0))
        candidates = recover_partial_workers([], [far_helmet, vest()], 640, 360)
        self.assertEqual(candidates, [])

    def test_vest_above_helmet_is_rejected(self):
        above = detection("vest", 0.27, (112.0, 100.0, 145.0, 120.0))
        candidates = recover_partial_workers([], [helmet(), above], 640, 360)
        self.assertEqual(candidates, [])

    def test_too_small_pair_is_rejected(self):
        tiny_helmet = detection("helmet", 0.62, (10.0, 10.0, 14.0, 14.0))
        tiny_vest = detection("vest", 0.27, (10.0, 14.0, 15.0, 18.0))
        candidates = recover_partial_workers(
            [], [tiny_helmet, tiny_vest], 640, 360
        )
        self.assertEqual(candidates, [])

    def test_candidate_limit_is_respected(self):
        config = PartialRecoveryConfig(max_candidates=1)
        second_helmet = detection("helmet", 0.60, (400.0, 179.0, 414.0, 194.0))
        second_vest = detection("vest", 0.26, (395.0, 196.0, 428.0, 220.0))
        candidates = recover_partial_workers(
            [],
            [helmet(), vest(), second_helmet, second_vest],
            640,
            360,
            config,
        )
        self.assertEqual(len(candidates), 1)

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            PartialRecoveryConfig(candidate_confidence_cap=1.5)
        with self.assertRaises(ValueError):
            PartialRecoveryConfig(max_candidates=0)


if __name__ == "__main__":
    unittest.main()
