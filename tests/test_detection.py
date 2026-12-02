from __future__ import annotations

import unittest

from src.detection import DetectionConfig


class DetectionConfigTests(unittest.TestCase):
    def test_person_and_ppe_resolutions_are_independent(self) -> None:
        config = DetectionConfig(person_imgsz=960, ppe_imgsz=640)
        self.assertEqual(config.person_imgsz, 960)
        self.assertEqual(config.ppe_imgsz, 640)

    def test_legacy_imgsz_sets_both_resolutions(self) -> None:
        config = DetectionConfig(imgsz=768)
        self.assertEqual(config.person_imgsz, 768)
        self.assertEqual(config.ppe_imgsz, 768)

    def test_rejects_non_positive_resolution(self) -> None:
        with self.assertRaises(ValueError):
            DetectionConfig(person_imgsz=0)
        with self.assertRaises(ValueError):
            DetectionConfig(ppe_imgsz=-1)


if __name__ == "__main__":
    unittest.main()
