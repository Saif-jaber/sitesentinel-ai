"""Tests for the Phase 9 experiment helpers."""

from __future__ import annotations

import unittest

from scripts.phase9_robustness import (
    EXPERIMENTS,
    box_iou,
    clamp_box,
    greedy_nms,
    nms_per_ppe_class,
    parse_experiments,
    tile_windows,
)
from src.detection.pipeline import Detection


def detection(
    class_name: str,
    confidence: float,
    coordinates: tuple[float, float, float, float],
) -> Detection:
    return Detection(
        detector="ppe_custom",
        class_id=0,
        class_name=class_name,
        confidence=confidence,
        x1=coordinates[0],
        y1=coordinates[1],
        x2=coordinates[2],
        y2=coordinates[3],
    )


class TestBoxHelpers(unittest.TestCase):
    def test_box_iou_identical(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_box_iou_disjoint(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_clamp_box(self):
        self.assertEqual(
            clamp_box([-5, -4, 700, 400], 640, 360),
            [0.0, 0.0, 640.0, 360.0],
        )


class TestTileWindows(unittest.TestCase):
    def test_tiles_cover_the_frame(self):
        width, height = 640, 360
        windows = tile_windows(width, height, grid=2, overlap=0.10)
        self.assertEqual(len(windows), 4)
        for x in range(0, width, 7):
            self.assertTrue(
                any(x1 <= x < x2 for x1, _, x2, _, _ in windows),
                f"column {x} is not covered",
            )
        for y in range(0, height, 7):
            self.assertTrue(
                any(y1 <= y < y2 for _, y1, _, y2, _ in windows),
                f"row {y} is not covered",
            )

    def test_tiles_have_overlap(self):
        windows = tile_windows(640, 360, grid=2, overlap=0.10)
        left = windows[0]
        right = windows[1]
        self.assertGreater(left[2], right[0])


class TestNms(unittest.TestCase):
    def test_greedy_nms_keeps_highest(self):
        first = detection("helmet", 0.9, (0, 0, 10, 10))
        second = detection("helmet", 0.8, (1, 1, 11, 11))
        kept = greedy_nms([first, second], iou_threshold=0.5)
        self.assertEqual(kept, [first])

    def test_ppe_nms_is_class_specific(self):
        helmet = detection("helmet", 0.9, (0, 0, 10, 10))
        helmet_duplicate = detection("helmet", 0.8, (1, 1, 11, 11))
        head = detection("head", 0.7, (0, 0, 10, 10))
        kept = nms_per_ppe_class(
            [helmet, helmet_duplicate, head],
            iou_threshold=0.5,
        )
        self.assertEqual(len(kept), 2)
        self.assertIn(helmet, kept)
        self.assertIn(head, kept)
        self.assertNotIn(helmet_duplicate, kept)


class TestExperimentSelection(unittest.TestCase):
    def test_parse_all(self):
        self.assertEqual(len(parse_experiments("all")), len(EXPERIMENTS))

    def test_parse_single(self):
        selected = parse_experiments("baseline")
        self.assertEqual([item.name for item in selected], ["baseline"])

    def test_parse_unknown(self):
        with self.assertRaises(ValueError):
            parse_experiments("baseline,does_not_exist")


if __name__ == "__main__":
    unittest.main()
