from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.dashboard.catalog import (
    discover_runs,
    load_run_frames,
    status_counts,
    worker_summary,
)
from src.dashboard.config import (
    configuration_payload,
    get_profile,
    profiles,
)
from src.dashboard.jobs import (
    DuplicateJobError,
    JobManager,
    UploadValidationError,
    fingerprint_files,
    stage_uploads,
)
from src.dashboard.reviews import (
    apply_reviews,
    load_reviews,
    review_counts,
    save_decision,
)
from src.violation import (
    OVERALL_COMPLIANT,
    OVERALL_MISSING_HELMET,
    OVERALL_UNCERTAIN,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGE_FILES = [
    "app_pages/overview.py",
    "app_pages/video_monitoring.py",
    "app_pages/worker_monitoring.py",
    "app_pages/alerts.py",
    "app_pages/analytics.py",
    "app_pages/video_history.py",
]
RUN_ID = "dashboard/runs/test-run"
VIDEO_NAME = "clip.mp4"


class FakeUpload:
    def __init__(self, name: str, data: bytes = b"fake-video"):
        self.name = name
        self._data = data

    def getbuffer(self):
        return memoryview(self._data)


def frame_row(
    frame_index: int,
    timestamp: float,
    status: str,
    temporal: str,
    alert_id: str = "",
) -> dict:
    return {
        "video": VIDEO_NAME,
        "frame_index": frame_index,
        "timestamp_seconds": timestamp,
        "processed_index": frame_index,
        "width": 320,
        "height": 240,
        "track_id": "1",
        "worker_id": "W001",
        "worker_candidate": True,
        "identity_confirmed": False,
        "person_detection_id": "P001",
        "person_confidence": 0.9,
        "frame_status": status,
        "overall_status": status,
        "overall_reason": "test",
        "helmet_status": status,
        "helmet_reason": "test",
        "helmet_confidence": 0.8,
        "vest_status": OVERALL_COMPLIANT,
        "vest_reason": "test",
        "vest_confidence": 0.8,
        "temporal_status": temporal,
        "temporal_reasons": "test",
        "window_frames": 15,
        "window_observations": 3,
        "potential_observations": 1 if status == OVERALL_MISSING_HELMET else 0,
        "compliant_observations": 1 if status == OVERALL_COMPLIANT else 0,
        "uncertain_observations": 1 if status == OVERALL_UNCERTAIN else 0,
        "potential_ratio": 0.6 if status == OVERALL_MISSING_HELMET else 0.0,
        "alert_active": bool(alert_id),
        "alert_started": False,
        "alert_ended": False,
        "alert_id": alert_id,
        "alert_start_frame": 1 if alert_id else "",
        "alert_start_time_seconds": 1.0 if alert_id else "",
        "alert_last_frame": 1 if alert_id else "",
        "alert_end_frame": 2 if alert_id else "",
        "alert_end_time_seconds": 2.0 if alert_id else "",
        "alert_end_reason": "recovered" if alert_id else "",
    }


def write_synthetic_run(
    output_root: Path,
    *,
    include_observation_totals: bool = True,
) -> Path:
    run_root = output_root / "dashboard" / "runs" / "test-run"
    video_dir = run_root / "clip"
    video_dir.mkdir(parents=True)
    frames = pd.DataFrame(
        [
            frame_row(0, 0.0, OVERALL_COMPLIANT, "COMPLIANT"),
            frame_row(
                1,
                1.0,
                OVERALL_MISSING_HELMET,
                "TEMPORALLY_PERSISTENT_POTENTIAL",
                "A001",
            ),
            frame_row(2, 2.0, OVERALL_UNCERTAIN, "INSUFFICIENT_EVIDENCE"),
        ]
    )
    frames.to_csv(video_dir / "frames.csv", index=False)
    pd.DataFrame(
        [
            {
                "alert_id": "A001",
                "track_id": "1",
                "worker_ids": "W001",
                "potential_types": "missing_helmet",
                "start_frame": 1,
                "start_time_seconds": 1.0,
                "last_frame": 1,
                "end_frame": 2,
                "end_time_seconds": 2.0,
                "observations": 3,
                "potential_observations": 1,
                "end_reason": "recovered",
                "identity_confirmed": False,
            }
        ]
    ).to_csv(video_dir / "alerts.csv", index=False)
    pd.DataFrame(
        [{"track_id": "1", "worker_id": "W001", "frame_index": 1}]
    ).to_csv(video_dir / "tracks.csv", index=False)
    pd.DataFrame(
        [{"frame_index": 1, "class_name": "person", "confidence": 0.9}]
    ).to_csv(video_dir / "detections.csv", index=False)
    summary = {
        "video": str(video_dir / VIDEO_NAME),
        "annotated_video": str(video_dir / "annotated.mp4"),
        "output_dir": str(video_dir),
        "processed_frames": 3,
        "tracks": 1,
        "alerts": 1,
        "duration_seconds": 3.0,
    }
    if include_observation_totals:
        summary["potential_observations"] = 1
        summary["persistent_observations"] = 1
    pd.DataFrame([summary]).to_csv(run_root / "summary.csv", index=False)
    metadata = {
        "created_utc": "2026-01-01T00:00:00+00:00",
        "configuration": configuration_payload("production"),
        "totals": {"processed_frames": 3, "tracks": 1, "alerts": 1},
    }
    (run_root / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )
    return run_root


class DashboardConfigTests(unittest.TestCase):
    def test_profiles_are_explicit_about_experimental_status(self) -> None:
        production = get_profile("production")
        experimental = get_profile("ppe_crop")
        self.assertFalse(production.experimental)
        self.assertTrue(experimental.experimental)
        self.assertTrue(experimental.caveat)
        self.assertEqual({profile.key for profile in profiles()}, {"production", "ppe_crop"})
        with self.assertRaises(ValueError):
            get_profile("unknown")

    def test_configuration_payload_contains_required_sections(self) -> None:
        payload = configuration_payload("production")
        self.assertEqual(payload["profile"], "production")
        self.assertFalse(payload["experimental"])
        self.assertIn("detection", payload)
        self.assertIn("association", payload)
        self.assertIn("violation", payload)
        self.assertIn("temporal", payload)
        self.assertIn("video", payload)


class DashboardUploadTests(unittest.TestCase):
    def test_stage_uploads_normalizes_names_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch(
                "src.dashboard.jobs.validate_video",
                return_value=SimpleNamespace(duration_seconds=1.5),
            ):
                batch_dir, paths = stage_uploads(
                    [
                        FakeUpload("../../Clip.MP4"),
                        FakeUpload("clip.mp4"),
                    ],
                    root=root,
                )
            self.assertTrue(batch_dir.is_dir())
            self.assertEqual(
                [path.name for path in paths],
                ["Clip.MP4", "clip_2.mp4"],
            )
            self.assertTrue(all(path.is_file() for path in paths))

    def test_stage_uploads_rejects_unsupported_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(UploadValidationError):
                stage_uploads([FakeUpload("notes.txt")], root=root)
            upload_root = root / "uploads"
            self.assertFalse(upload_root.exists() and any(upload_root.iterdir()))

    def test_fingerprint_is_order_independent_and_profile_aware(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "a.mp4"
            second = Path(temp) / "b.mp4"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            forward = fingerprint_files([first, second], "production")
            reverse = fingerprint_files([second, first], "production")
            self.assertEqual(forward, reverse)
            self.assertNotEqual(
                forward,
                fingerprint_files([first, second], "ppe_crop"),
            )
            second.write_bytes(b"changed")
            self.assertNotEqual(
                forward,
                fingerprint_files([first, second], "production"),
            )


class DashboardReviewTests(unittest.TestCase):
    def test_save_decision_updates_existing_row(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reviews.csv"
            save_decision(
                RUN_ID,
                VIDEO_NAME,
                "A001",
                "supported",
                "visible helmet gap",
                path=path,
            )
            save_decision(
                RUN_ID,
                VIDEO_NAME,
                "A001",
                "unsupported",
                "reviewed again",
                path=path,
            )
            frame = load_reviews(path)
            self.assertEqual(len(frame), 1)
            self.assertEqual(frame.iloc[0]["decision"], "unsupported")
            self.assertEqual(frame.iloc[0]["notes"], "reviewed again")

    def test_apply_reviews_adds_unreviewed_defaults(self) -> None:
        alerts = pd.DataFrame(
            [
                {
                    "run_id": RUN_ID,
                    "video_name": VIDEO_NAME,
                    "alert_id": "A001",
                },
                {
                    "run_id": RUN_ID,
                    "video_name": VIDEO_NAME,
                    "alert_id": "A002",
                },
            ]
        )
        reviews = pd.DataFrame(
            [
                {
                    "run_id": RUN_ID,
                    "video": VIDEO_NAME,
                    "alert_id": "A001",
                    "decision": "supported",
                    "notes": "ok",
                    "reviewed_utc": "now",
                }
            ]
        )
        merged = apply_reviews(alerts, reviews)
        self.assertEqual(merged.loc[0, "review_decision"], "supported")
        self.assertEqual(merged.loc[1, "review_decision"], "unreviewed")
        counts = review_counts(merged)
        self.assertEqual(counts["supported"], 1)
        self.assertEqual(counts["unreviewed"], 1)

    def test_invalid_decision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                save_decision(
                    RUN_ID,
                    VIDEO_NAME,
                    "A001",
                    "confirmed",
                    path=Path(temp) / "reviews.csv",
                )


class DashboardCatalogTests(unittest.TestCase):
    def test_synthetic_run_is_discovered_and_summarized(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_synthetic_run(root)
            with patch.dict(
                os.environ,
                {"SITESENTINEL_OUTPUT_ROOT": str(root)},
            ):
                runs = discover_runs()
                self.assertEqual(len(runs), 1)
                run = runs[0]
                self.assertEqual(run.run_id, RUN_ID)
                self.assertEqual(run.video_count, 1)
                self.assertEqual(run.alert_count, 1)
                self.assertFalse(run.experimental)
                self.assertEqual(run.profile, "production")
                frames = load_run_frames(run)
                self.assertEqual(len(frames), 3)
                counts = status_counts(frames)
                self.assertEqual(counts[OVERALL_MISSING_HELMET], 1)
                workers = worker_summary(frames)
                self.assertEqual(len(workers), 1)
                self.assertEqual(int(workers.iloc[0]["alerts"]), 1)

    def test_observation_totals_fall_back_to_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_synthetic_run(root, include_observation_totals=False)
            with patch.dict(
                os.environ,
                {"SITESENTINEL_OUTPUT_ROOT": str(root)},
            ):
                run = discover_runs()[0]
                self.assertEqual(run.potential_observations, 1)
                self.assertEqual(run.totals["persistent_observations"], 1)

    def test_saved_review_merges_into_catalog_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_synthetic_run(root)
            with patch.dict(
                os.environ,
                {"SITESENTINEL_OUTPUT_ROOT": str(root)},
            ):
                from src.dashboard.ui import runs_alerts

                save_decision(
                    RUN_ID,
                    VIDEO_NAME,
                    "A001",
                    "supported",
                    "test review",
                )
                alerts = runs_alerts(discover_runs()[0])
                self.assertEqual(alerts.iloc[0]["review_decision"], "supported")
                self.assertEqual(alerts.iloc[0]["review_notes"], "test review")


class DashboardJobManagerTests(unittest.TestCase):
    def test_running_manifest_is_marked_interrupted_on_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_dir = root / "runs" / "stale"
            run_dir.mkdir(parents=True)
            (run_dir / "job.json").write_text(
                json.dumps(
                    {
                        "job_id": "stale",
                        "status": "running",
                        "created_utc": "2026-01-01T00:00:00+00:00",
                    }
                ),
                encoding="utf-8",
            )
            manager = JobManager(root=root)
            try:
                self.assertEqual(manager.get("stale")["status"], "interrupted")
            finally:
                manager._executor.shutdown(wait=False)

    def test_active_fingerprint_prevents_duplicate_submission(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "clip.mp4"
            video.write_bytes(b"video")
            manager = JobManager(root=root)
            try:
                manager._jobs["existing"] = {
                    "job_id": "existing",
                    "status": "running",
                    "fingerprint": "abc123",
                    "created_utc": "2026-01-01T00:00:00+00:00",
                }
                with self.assertRaises(DuplicateJobError):
                    manager.submit([video], "production", fingerprint="abc123")
            finally:
                manager._executor.shutdown(wait=False)


class DashboardAppTests(unittest.TestCase):
    def test_entrypoint_and_pages_render_without_exceptions(self) -> None:
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_synthetic_run(root)
            with patch.dict(
                os.environ,
                {"SITESENTINEL_OUTPUT_ROOT": str(root)},
            ):
                app = AppTest.from_file(
                    str(PROJECT_ROOT / "streamlit_app.py"),
                    default_timeout=120,
                )
                app.run()
                self.assertEqual(list(app.exception), [])
                self.assertTrue(any("Overview" in item.value for item in app.title))
                for relative in PAGE_FILES:
                    page = AppTest.from_file(
                        str(PROJECT_ROOT / relative),
                        default_timeout=120,
                    )
                    page.session_state["global_run_id"] = RUN_ID
                    page.run()
                    self.assertEqual(
                        list(page.exception),
                        [],
                        msg=f"{relative} raised an exception",
                    )


if __name__ == "__main__":
    unittest.main()
