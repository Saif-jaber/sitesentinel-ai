from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.evaluation.annotations import (
    ALERT_FIELDS,
    DETECTION_CLASSES,
    MANIFEST_FIELDS,
    SEQUENCE_FIELDS,
    validate_annotation_pack,
    write_csv,
)
from src.evaluation.matching import (
    average_precision,
    box_contains,
    box_iou,
    detection_metrics,
    height_bucket,
    is_edge_touching,
    match_image,
    mean_average_precision,
    recall_by_group,
)


def _manifest_row(sample_id: str, frame_index: int, split: str) -> dict:
    row = {field: "" for field in MANIFEST_FIELDS}
    row.update(
        {
            "sample_id": sample_id,
            "video": "v.mp4",
            "video_key": "v",
            "source_video": "datasets/v.mp4",
            "frame_index": str(frame_index),
            "timestamp_seconds": "0.0",
            "width": "100",
            "height": "100",
            "fps": "25",
            "frame_path": f"frames/{sample_id}.jpg",
            "double_annotation": "false",
            "split": split,
            "status": "ready_for_annotation",
        }
    )
    return row


def _sequence_row(sequence_id: str, split: str, start: int, end: int) -> dict:
    row = {field: "" for field in SEQUENCE_FIELDS}
    row.update(
        {
            "sequence_id": sequence_id,
            "video": "v.mp4",
            "video_key": "v",
            "source_video": "datasets/v.mp4",
            "start_frame": str(start),
            "end_frame": str(end),
            "start_time_seconds": "0.0",
            "end_time_seconds": "1.0",
            "duration_seconds": "1.0",
            "fps": "25",
            "frames": str(end - start + 1),
            "split": split,
        }
    )
    return row


def _make_pack(
    root: Path,
    *,
    manifest_rows: list[dict],
    sequence_rows: list[dict],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    for row in manifest_rows:
        frame_path = root / str(row["frame_path"])
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        frame_path.write_bytes(b"frame")
    write_csv(
        root / "annotation_manifest.csv",
        manifest_rows,
        MANIFEST_FIELDS,
    )
    write_csv(
        root / "sequence_manifest.csv",
        sequence_rows,
        SEQUENCE_FIELDS,
    )


class BoxMatchingTests(unittest.TestCase):
    def test_iou_and_contains(self):
        box = [10, 10, 20, 20]
        self.assertAlmostEqual(box_iou(box, box), 1.0)
        self.assertAlmostEqual(box_iou(box, [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(box_contains([0, 0, 20, 20], [5, 5, 10, 10]), 1.0)
        self.assertAlmostEqual(box_contains(box, [10, 10, 30, 30]), 0.25)

    def test_buckets_and_edge(self):
        self.assertEqual(height_bucket(20), "under_32")
        self.assertEqual(height_bucket(32), "32_to_96")
        self.assertEqual(height_bucket(96), "32_to_96")
        self.assertEqual(height_bucket(97), "over_96")
        self.assertTrue(is_edge_touching([0, 5, 10, 20], 100, 100))
        self.assertFalse(is_edge_touching([5, 5, 90, 90], 100, 100))

    def test_true_positive(self):
        result = match_image(
            [{"cls": 0, "xyxy": [0, 0, 10, 10]}],
            [{"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]}],
        )
        self.assertEqual(result.predictions[0]["status"], "tp")
        self.assertTrue(result.gt[0]["matched"])

    def test_cross_class_and_false_positive(self):
        result = match_image(
            [{"cls": 0, "xyxy": [0, 0, 10, 10]}],
            [
                {"cls": 1, "conf": 0.9, "xyxy": [0, 0, 10, 10]},
                {"cls": 0, "conf": 0.8, "xyxy": [50, 50, 60, 60]},
            ],
        )
        by_conf = {pred["conf"]: pred for pred in result.predictions}
        self.assertEqual(by_conf[0.9]["status"], "cross_class")
        self.assertEqual(by_conf[0.8]["status"], "fp")

    def test_duplicate_prediction(self):
        result = match_image(
            [{"cls": 0, "xyxy": [0, 0, 10, 10]}],
            [
                {"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]},
                {"cls": 0, "conf": 0.8, "xyxy": [0, 0, 10, 10]},
            ],
        )
        by_conf = {pred["conf"]: pred for pred in result.predictions}
        self.assertEqual(by_conf[0.9]["status"], "tp")
        self.assertEqual(by_conf[0.8]["status"], "fp")
        self.assertTrue(by_conf[0.8]["duplicate"])

    def test_ignored_ground_truth(self):
        result = match_image(
            [{"cls": 0, "xyxy": [0, 0, 10, 10], "ignore": True}],
            [{"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]}],
        )
        self.assertEqual(result.predictions[0]["status"], "ignored")
        metrics = detection_metrics(
            [
                {
                    "gt": [{"cls": 0, "xyxy": [0, 0, 10, 10], "ignore": True}],
                    "predictions": [
                        {"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]}
                    ],
                }
            ]
        )
        overall = metrics["overall"]
        self.assertEqual(overall["tp"], 0)
        self.assertEqual(overall["fn"], 0)
        self.assertEqual(overall["ignored_gt"], 1)
        self.assertEqual(overall["ignored_predictions"], 1)

    def test_detection_metrics_counts(self):
        metrics = detection_metrics(
            [
                {
                    "gt": [
                        {"cls": 0, "xyxy": [0, 0, 10, 10]},
                        {"cls": 2, "xyxy": [20, 20, 30, 30]},
                    ],
                    "predictions": [
                        {"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]},
                        {"cls": 1, "conf": 0.8, "xyxy": [40, 40, 50, 50]},
                    ],
                }
            ],
            class_names=DETECTION_CLASSES,
        )
        overall = metrics["overall"]
        self.assertEqual(overall["gt"], 2)
        self.assertEqual(overall["tp"], 1)
        self.assertEqual(overall["fp"], 1)
        self.assertEqual(overall["fn"], 1)
        self.assertAlmostEqual(overall["precision"], 0.5)
        self.assertAlmostEqual(overall["recall"], 0.5)
        self.assertAlmostEqual(overall["f1"], 0.5)

    def test_average_precision(self):
        frames = [
            {
                "gt": [{"cls": 0, "xyxy": [0, 0, 10, 10]}],
                "predictions": [
                    {"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]},
                    {"cls": 0, "conf": 0.8, "xyxy": [50, 50, 60, 60]},
                ],
            }
        ]
        self.assertAlmostEqual(
            average_precision(frames, 0, iou_threshold=0.5), 1.0
        )
        payload = mean_average_precision(frames, [0], iou_thresholds=(0.5,))
        self.assertAlmostEqual(payload["overall"]["map"], 1.0)

    def test_grouped_recall(self):
        frames = [
            {
                "gt": [{"cls": 0, "xyxy": [0, 0, 10, 10]}],
                "predictions": [{"cls": 0, "conf": 0.9, "xyxy": [0, 0, 10, 10]}],
                "group": "large",
            },
            {
                "gt": [{"cls": 0, "xyxy": [0, 0, 10, 10]}],
                "predictions": [],
                "group": "small",
            },
        ]
        groups = recall_by_group(frames, lambda box, frame: frame["group"])
        self.assertEqual(groups["large"]["recall"], 1.0)
        self.assertEqual(groups["small"]["recall"], 0.0)


class AnnotationValidationTests(unittest.TestCase):
    def test_yolo_label_parsing(self):
        from src.evaluation.annotations import load_yolo_labels

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text(
                "0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.1 0.1\n",
                encoding="utf-8",
            )
            labels, errors = load_yolo_labels(path, 100, 100)
        self.assertEqual(errors, [])
        self.assertEqual([label.class_id for label in labels], [0, 1])
        self.assertEqual(labels[0].class_name, "person")
        self.assertAlmostEqual(labels[0].x1, 40.0)
        self.assertAlmostEqual(labels[0].y1, 30.0)

    def test_yolo_label_errors(self):
        from src.evaluation.annotations import load_yolo_labels

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text(
                "9 0.5 0.5 0.2 0.2\n0 0.5 0.5\n0 1.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )
            labels, errors = load_yolo_labels(path, 100, 100)
        self.assertEqual(labels, [])
        self.assertEqual(len(errors), 3)

    def test_separated_shared_video_has_no_split_leak_issue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_pack(
                root,
                manifest_rows=[
                    _manifest_row("dev1", 0, "development"),
                    _manifest_row("hold1", 30, "heldout"),
                ],
                sequence_rows=[
                    _sequence_row("seq_dev", "development", 0, 5),
                    _sequence_row("seq_hold", "heldout", 30, 35),
                ],
            )
            pack = validate_annotation_pack(root)
        self.assertFalse(
            any(issue.target == "split_leak" for issue in pack.issues)
        )

    def test_cross_split_near_frame_leak_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_pack(
                root,
                manifest_rows=[
                    _manifest_row("dev1", 0, "development"),
                    _manifest_row("hold1", 10, "heldout"),
                ],
                sequence_rows=[
                    _sequence_row("seq_dev", "development", 0, 5),
                    _sequence_row("seq_hold", "heldout", 30, 35),
                ],
            )
            pack = validate_annotation_pack(root)
        self.assertTrue(
            any(
                issue.target == "split_leak" and issue.severity == "error"
                for issue in pack.errors
            )
        )

    def test_cross_split_frame_leak_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_pack(
                root,
                manifest_rows=[
                    _manifest_row("dev1", 0, "development"),
                    _manifest_row("hold1", 0, "heldout"),
                ],
                sequence_rows=[
                    _sequence_row("seq_dev", "development", 0, 5),
                    _sequence_row("seq_hold", "heldout", 10, 15),
                ],
            )
            pack = validate_annotation_pack(root)
        self.assertTrue(
            any(
                issue.target == "split_leak" and issue.severity == "error"
                for issue in pack.errors
            )
        )

    def test_cross_split_near_sequence_leak_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_pack(
                root,
                manifest_rows=[
                    _manifest_row("dev1", 0, "development"),
                    _manifest_row("hold1", 30, "heldout"),
                ],
                sequence_rows=[
                    _sequence_row("seq_dev", "development", 0, 5),
                    _sequence_row("seq_hold", "heldout", 10, 15),
                ],
            )
            pack = validate_annotation_pack(root)
        self.assertTrue(
            any(
                issue.target == "split_leak"
                and issue.severity == "error"
                and "frame(s) apart" in issue.message
                for issue in pack.errors
            )
        )

    def test_alert_ids_are_scoped_by_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_pack(
                root,
                manifest_rows=[_manifest_row("dev1", 0, "development")],
                sequence_rows=[_sequence_row("seq_dev", "development", 0, 5)],
            )
            alert_rows = []
            for video in ("vid1.mp4", "vid2.mp4"):
                row = {field: "" for field in ALERT_FIELDS}
                row.update({"alert_id": "ALT0001", "video": video})
                alert_rows.append(row)
            write_csv(
                root / "annotations" / "alerts" / "alert_review.csv",
                alert_rows,
                ALERT_FIELDS,
            )
            pack = validate_annotation_pack(root)
        self.assertFalse(
            any(
                issue.target == "alerts"
                and "duplicate alert_id" in issue.message
                for issue in pack.errors
            )
        )


if __name__ == "__main__":
    unittest.main()
