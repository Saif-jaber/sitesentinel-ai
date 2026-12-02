from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.violation import (
    OVERALL_COMPLIANT,
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_UNCERTAIN,
)
from src.video.io import (
    InvalidVideoError,
    UnsupportedVideoError,
    validate_video,
)
from src.video.output import write_phase6_outputs
from src.video.temporal import TemporalConfig, TemporalTracker
from src.video.types import (
    TEMPORAL_FRAME_LEVEL_POTENTIAL,
    TEMPORAL_INSUFFICIENT_EVIDENCE,
    TEMPORAL_NO_CURRENT_POTENTIAL,
    TEMPORAL_PERSISTENT_POTENTIAL,
    VideoFrameResult,
)
from src.video.visualization import draw_frame_annotation


def _config(**overrides) -> TemporalConfig:
    values = {
        "history_window_frames": 5,
        "reset_after_lost_frames": 3,
        "min_potential_observations": 3,
        "min_potential_ratio": 0.60,
        "clear_confirm_frames": 2,
    }
    values.update(overrides)
    return TemporalConfig(**values)


def _update(
    tracker: TemporalTracker,
    track_id: int,
    frame_index: int,
    status: str,
    worker_id: str = "W001",
):
    return tracker.update(
        track_id=track_id,
        frame_index=frame_index,
        timestamp_seconds=frame_index / 10.0,
        overall_status=status,
        helmet_status=(
            "POTENTIAL_MISSING"
            if status == OVERALL_MISSING_HELMET
            else "UNCERTAIN"
        ),
        vest_status="UNCERTAIN",
        worker_id=worker_id,
        person_confidence=0.90,
    )


class TemporalAggregationTests(unittest.TestCase):
    def test_single_potential_is_frame_level_only(self) -> None:
        tracker = TemporalTracker(_config())
        result = _update(tracker, 1, 0, OVERALL_MISSING_HELMET)
        self.assertEqual(result.temporal_status, TEMPORAL_FRAME_LEVEL_POTENTIAL)
        self.assertFalse(result.alert_active)
        self.assertFalse(result.alert_started)
        self.assertEqual(tracker.alert_dicts(), [])

    def test_repeated_potential_starts_persistent_alert(self) -> None:
        tracker = TemporalTracker(_config())
        _update(tracker, 1, 0, OVERALL_MISSING_HELMET)
        _update(tracker, 1, 1, OVERALL_MISSING_HELMET)
        third = _update(tracker, 1, 2, OVERALL_MISSING_HELMET)
        self.assertEqual(
            third.temporal_status, TEMPORAL_PERSISTENT_POTENTIAL
        )
        self.assertTrue(third.alert_active)
        self.assertTrue(third.alert_started)
        self.assertEqual(third.potential_observations, 3)
        self.assertEqual(tracker.track_summaries()[0]["alert_count"], 1)

    def test_alert_record_includes_threshold_window_evidence(self) -> None:
        tracker = TemporalTracker(_config())
        statuses = [
            OVERALL_MISSING_HELMET,
            OVERALL_UNCERTAIN,
            OVERALL_UNCERTAIN,
            OVERALL_MISSING_HELMET,
            OVERALL_MISSING_HELMET,
        ]
        for frame, status in enumerate(statuses):
            _update(tracker, 1, frame, status)
        tracker.finalize()
        record = tracker.alert_dicts()[0]
        self.assertEqual(record["start_frame"], 0)
        self.assertEqual(record["observations"], 5)
        self.assertEqual(record["potential_observations"], 3)

    def test_uncertain_does_not_start_alert(self) -> None:
        tracker = TemporalTracker(_config())
        for frame in range(5):
            result = _update(tracker, 1, frame, OVERALL_UNCERTAIN)
        self.assertEqual(result.temporal_status, TEMPORAL_INSUFFICIENT_EVIDENCE)
        self.assertFalse(result.alert_active)
        self.assertEqual(tracker.alert_dicts(), [])

    def test_potential_ratio_below_threshold_does_not_alert(self) -> None:
        config = _config(min_potential_observations=2, min_potential_ratio=0.90)
        tracker = TemporalTracker(config)
        _update(tracker, 1, 0, OVERALL_UNCERTAIN)
        _update(tracker, 1, 1, OVERALL_MISSING_HELMET)
        frame_level = _update(tracker, 1, 2, OVERALL_MISSING_HELMET)
        self.assertEqual(
            frame_level.temporal_status, TEMPORAL_FRAME_LEVEL_POTENTIAL
        )
        result = _update(tracker, 1, 3, OVERALL_UNCERTAIN)
        self.assertEqual(result.temporal_status, TEMPORAL_INSUFFICIENT_EVIDENCE)
        self.assertFalse(result.alert_active)
        self.assertEqual(tracker.alert_dicts(), [])

    def test_compliant_clears_alert_after_confirmation(self) -> None:
        tracker = TemporalTracker(_config())
        for frame in range(3):
            _update(tracker, 1, frame, OVERALL_MISSING_HELMET)
        pending = _update(tracker, 1, 3, OVERALL_COMPLIANT)
        self.assertEqual(pending.temporal_status, TEMPORAL_PERSISTENT_POTENTIAL)
        self.assertTrue(pending.recovery_pending)
        cleared = _update(tracker, 1, 4, OVERALL_COMPLIANT)
        self.assertEqual(cleared.temporal_status, TEMPORAL_NO_CURRENT_POTENTIAL)
        self.assertTrue(cleared.alert_ended)
        self.assertEqual(cleared.alert_end_reason, "recovered")
        self.assertEqual(len(tracker.alert_dicts()), 1)

    def test_uncertain_does_not_clear_active_alert(self) -> None:
        tracker = TemporalTracker(_config())
        for frame in range(3):
            _update(tracker, 1, frame, OVERALL_MISSING_HELMET)
        result = _update(tracker, 1, 3, OVERALL_UNCERTAIN)
        self.assertEqual(result.temporal_status, TEMPORAL_PERSISTENT_POTENTIAL)
        self.assertTrue(result.alert_active)
        self.assertFalse(result.alert_ended)
        self.assertEqual(tracker.alert_dicts(), [])

    def test_new_track_does_not_inherit_history(self) -> None:
        tracker = TemporalTracker(_config())
        _update(tracker, 1, 0, OVERALL_MISSING_HELMET)
        _update(tracker, 1, 1, OVERALL_MISSING_HELMET)
        result = _update(tracker, 2, 2, OVERALL_MISSING_HELMET)
        self.assertEqual(result.track_id, 2)
        self.assertEqual(result.temporal_status, TEMPORAL_FRAME_LEVEL_POTENTIAL)
        self.assertFalse(result.alert_active)

    def test_track_loss_resets_history(self) -> None:
        tracker = TemporalTracker(_config())
        _update(tracker, 1, 0, OVERALL_MISSING_HELMET)
        _update(tracker, 1, 1, OVERALL_MISSING_HELMET)
        expired = tracker.expire(6, 0.6)
        self.assertEqual(len(expired), 1)
        self.assertFalse(expired[0].alert_ended)
        result = _update(tracker, 1, 7, OVERALL_MISSING_HELMET)
        self.assertEqual(result.temporal_status, TEMPORAL_FRAME_LEVEL_POTENTIAL)
        self.assertEqual(result.window_observations, 1)

    def test_track_loss_closes_active_alert(self) -> None:
        tracker = TemporalTracker(_config())
        for frame in range(3):
            _update(tracker, 1, frame, OVERALL_MISSING_HELMET)
        expired = tracker.expire(7, 0.7)
        self.assertEqual(len(expired), 1)
        self.assertTrue(expired[0].alert_ended)
        self.assertEqual(expired[0].alert_end_reason, "track_lost")
        self.assertEqual(len(tracker.alert_dicts()), 1)
        self.assertEqual(tracker.alert_dicts()[0]["end_reason"], "track_lost")

    def test_finalize_closes_active_alert(self) -> None:
        tracker = TemporalTracker(_config())
        for frame in range(3):
            _update(tracker, 1, frame, OVERALL_MISSING_HELMET)
        finalized = tracker.finalize()
        self.assertEqual(len(finalized), 1)
        self.assertTrue(finalized[0].alert_ended)
        self.assertEqual(finalized[0].alert_end_reason, "video_end")
        self.assertEqual(len(tracker.alert_dicts()), 1)

    def test_config_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            TemporalConfig(history_window_frames=0)
        with self.assertRaises(ValueError):
            TemporalConfig(min_potential_ratio=1.5)
        with self.assertRaises(ValueError):
            TemporalConfig(clear_confirm_frames=0)
        with self.assertRaises(ValueError):
            TemporalConfig(reset_after_lost_frames=0)


class VisualizationTests(unittest.TestCase):
    def test_annotation_uses_side_panel_for_track_status(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        workers = []
        for index in range(10):
            workers.append(
                {
                    "track_id": index + 1,
                    "worker_id": f"W{index + 1:03d}",
                    "person_bbox": [20, 80, 90, 220],
                    "helmet": {"status": "POTENTIAL_MISSING"},
                    "vest": {"status": "UNCERTAIN"},
                    "temporal": {
                        "temporal_status": TEMPORAL_PERSISTENT_POTENTIAL,
                        "alert_active": True,
                    },
                }
            )
        result = VideoFrameResult(
            frame_index=4,
            timestamp_seconds=0.3,
            processed_index=4,
            width=320,
            height=240,
            workers=workers,
            ppe_detections=[
                {
                    "class_name": "head",
                    "bbox": [30, 85, 70, 120],
                }
            ],
        )
        annotated = draw_frame_annotation(frame, result, "sample.mp4", 12.0)
        self.assertEqual(annotated.shape, (240, 530, 3))
        self.assertGreater(int(annotated[:, 325:].sum()), 0)


class VideoOutputTests(unittest.TestCase):
    def test_phase6_summary_includes_observation_totals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            frames = [
                SimpleNamespace(
                    frame_status_counts={
                        OVERALL_COMPLIANT: 0,
                        OVERALL_MISSING_HELMET: 1,
                        OVERALL_MISSING_VEST: 0,
                        OVERALL_MISSING_BOTH: 0,
                        OVERALL_UNCERTAIN: 0,
                    },
                    workers=[
                        {
                            "temporal": {
                                "temporal_status": TEMPORAL_PERSISTENT_POTENTIAL
                            }
                        }
                    ],
                ),
                SimpleNamespace(
                    frame_status_counts={
                        OVERALL_COMPLIANT: 0,
                        OVERALL_MISSING_HELMET: 0,
                        OVERALL_MISSING_VEST: 1,
                        OVERALL_MISSING_BOTH: 0,
                        OVERALL_UNCERTAIN: 0,
                    },
                    workers=[
                        {
                            "temporal": {
                                "temporal_status": TEMPORAL_NO_CURRENT_POTENTIAL
                            }
                        }
                    ],
                ),
            ]
            result = SimpleNamespace(
                metadata=SimpleNamespace(
                    path=Path("clip.mp4"),
                    fps=10.0,
                    frame_count=2,
                    duration_seconds=0.2,
                ),
                output_dir=output_dir,
                frames=frames,
                track_summaries=[],
                alerts=[],
                performance={},
                processed_frames=2,
                skipped_frames=0,
                failed_reads=0,
                annotated_path="",
            )
            write_phase6_outputs([result], [], {}, output_dir)
            with (output_dir / "summary.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["potential_observations"], "2")
            self.assertEqual(row["persistent_observations"], "1")
            self.assertEqual(row["persistent_frame_observations"], "1")


class VideoInputTests(unittest.TestCase):
    def test_validate_readable_video(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.mp4"
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                5.0,
                (32, 24),
            )
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
            writer.release()
            metadata = validate_video(path)
            self.assertEqual(metadata.width, 32)
            self.assertEqual(metadata.height, 24)
            self.assertAlmostEqual(metadata.fps, 5.0, places=2)
            self.assertGreaterEqual(metadata.frame_count, 4)

    def test_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.txt"
            path.write_text("not a video", encoding="utf-8")
            with self.assertRaises(UnsupportedVideoError):
                validate_video(path)

    def test_unreadable_video(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.mp4"
            path.write_bytes(b"not a real video")
            with self.assertRaises(InvalidVideoError):
                validate_video(path)

    def test_missing_video(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "missing.mp4"
            with self.assertRaises(FileNotFoundError):
                validate_video(path)


if __name__ == "__main__":
    unittest.main()

