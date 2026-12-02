"""Background video-inference jobs for the Streamlit dashboard."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.dashboard.config import (
    dashboard_root,
    get_profile,
    build_configs,
    build_detector,
    configuration_payload,
)
from src.video.io import validate_video
from src.video.output import write_phase6_outputs
from src.video.pipeline import process_videos
from src.video.types import VIDEO_EXTENSIONS

ACTIVE_STATUSES = {"queued", "running"}
FINAL_STATUSES = {"completed", "partial", "failed", "interrupted"}


class DuplicateJobError(RuntimeError):
    def __init__(self, existing_job_id: str):
        super().__init__(f"An identical job is already active: {existing_job_id}")
        self.existing_job_id = existing_job_id


class UploadValidationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(name: str) -> str:
    stem = Path(str(name)).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" .")
    return cleaned or "video.mp4"


def fingerprint_files(
    video_paths: Iterable[Path | str],
    profile_key: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(profile_key.encode("utf-8"))
    for raw_path in sorted(Path(path) for path in video_paths):
        digest.update(raw_path.name.encode("utf-8"))
        with open(raw_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def stage_uploads(
    uploaded_files,
    root: Path | None = None,
) -> tuple[Path, list[Path]]:
    upload_root = (root or dashboard_root()) / "uploads"
    batch_dir = upload_root / uuid.uuid4().hex[:12]
    batch_dir.mkdir(parents=True, exist_ok=False)
    paths: list[Path] = []
    used_names: set[str] = set()
    try:
        for uploaded in uploaded_files:
            name = _safe_name(uploaded.name)
            extension = Path(name).suffix.lower()
            if extension not in VIDEO_EXTENSIONS:
                raise UploadValidationError(
                    f"Unsupported video format for {name}. Use "
                    + ", ".join(sorted(VIDEO_EXTENSIONS))
                    + "."
                )
            candidate = name
            counter = 2
            stem = Path(name).stem
            while candidate.lower() in used_names:
                candidate = f"{stem}_{counter}{extension}"
                counter += 1
            used_names.add(candidate.lower())
            path = batch_dir / candidate
            path.write_bytes(uploaded.getbuffer())
            try:
                metadata = validate_video(path)
            except Exception as exc:
                raise UploadValidationError(f"{name}: {exc}") from exc
            if metadata.duration_seconds <= 0:
                raise UploadValidationError(
                    f"{name}: video duration could not be determined."
                )
            paths.append(path)
        if not paths:
            raise UploadValidationError("No video files were supplied.")
        return batch_dir, paths
    except Exception:
        shutil.rmtree(batch_dir, ignore_errors=True)
        raise


class JobManager:
    def __init__(
        self,
        root: Path | None = None,
        max_workers: int = 1,
    ):
        self.root = root or dashboard_root()
        self.runs_root = self.root / "runs"
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="sitesentinel-job",
        )
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._load_existing()

    def _manifest_path(self, job_id: str) -> Path:
        return self.runs_root / job_id / "job.json"

    def _write(self, job: dict) -> None:
        path = self._manifest_path(job["job_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        job["updated_utc"] = _now()
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(job, indent=2, default=str),
            encoding="utf-8",
        )
        temp.replace(path)

    def _load_existing(self) -> None:
        for path in sorted(self.runs_root.glob("*/job.json")):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if job.get("status") in ACTIVE_STATUSES:
                job["status"] = "interrupted"
                job["error"] = (
                    "The dashboard process stopped before this job finished."
                )
                job["finished_utc"] = job.get("finished_utc") or _now()
                try:
                    self._write(job)
                except OSError:
                    pass
            self._jobs[job["job_id"]] = job

    def list_jobs(self) -> list[dict]:
        with self._lock:
            jobs = [dict(job) for job in self._jobs.values()]
        jobs.sort(key=lambda job: job.get("created_utc", ""), reverse=True)
        return jobs

    def get(self, job_id: str) -> dict:
        with self._lock:
            if job_id in self._jobs:
                return dict(self._jobs[job_id])
        path = self._manifest_path(job_id)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        raise KeyError(f"Unknown job: {job_id}")

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                path = self._manifest_path(job_id)
                if not path.is_file():
                    raise KeyError(f"Unknown job: {job_id}")
                job = json.loads(path.read_text(encoding="utf-8"))
            if job.get("status") in ACTIVE_STATUSES:
                raise RuntimeError(
                    "Wait for this video to finish processing before deleting it."
                )

            self._manifest_path(job_id).unlink(missing_ok=True)
            self._jobs.pop(job_id, None)

        shutil.rmtree(self.runs_root / job_id, ignore_errors=True)

        uploads_root = (self.root / "uploads").resolve()
        for raw_path in job.get("source_files") or []:
            path = Path(raw_path)
            try:
                resolved = path.resolve()
                resolved.relative_to(uploads_root)
            except (OSError, ValueError):
                continue
            try:
                resolved.unlink(missing_ok=True)
            except OSError:
                continue
            parent = resolved.parent
            try:
                if parent != uploads_root and parent.is_dir() and not any(
                    parent.iterdir()
                ):
                    parent.rmdir()
            except OSError:
                pass

    def active_duplicate(self, fingerprint: str) -> str | None:
        with self._lock:
            for job in self._jobs.values():
                if (
                    job.get("status") in ACTIVE_STATUSES
                    and job.get("fingerprint") == fingerprint
                ):
                    return str(job["job_id"])
        return None

    def submit(
        self,
        video_paths: Iterable[Path | str],
        profile_key: str,
        fingerprint: str | None = None,
    ) -> str:
        paths = [Path(path) for path in video_paths]
        if not paths:
            raise ValueError("At least one video is required.")
        profile = get_profile(profile_key)
        fingerprint = fingerprint or fingerprint_files(paths, profile.key)
        duplicate = self.active_duplicate(fingerprint)
        if duplicate is not None:
            raise DuplicateJobError(duplicate)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        job_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
        job = {
            "job_id": job_id,
            "created_utc": _now(),
            "updated_utc": _now(),
            "started_utc": "",
            "finished_utc": "",
            "status": "queued",
            "profile": profile.key,
            "profile_label": profile.label,
            "experimental": profile.experimental,
            "fingerprint": fingerprint,
            "source_files": [str(path) for path in paths],
            "video_names": [path.name for path in paths],
            "video_count": len(paths),
            "current_video": "",
            "video_index": 0,
            "processed_frames": 0,
            "source_frames": 0,
            "progress": 0.0,
            "output_dir": str(self.runs_root / job_id),
            "result_run_id": "",
            "errors": [],
            "error": "",
            "totals": {},
        }
        with self._lock:
            self._jobs[job_id] = job
            self._write(job)
        self._executor.submit(self._run, job_id)
        return job_id

    def _update_progress(self, job_id: str, payload: dict) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "running"
            job["current_video"] = payload.get("video_name", "")
            job["video_index"] = int(payload.get("video_index", 0))
            job["processed_frames"] = int(
                payload.get("processed_frames", 0)
            )
            job["source_frames"] = int(payload.get("source_frames", 0))
            job["progress"] = float(payload.get("overall_fraction", 0.0))
            self._write(job)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = dict(self._jobs[job_id])
            job["status"] = "running"
            job["started_utc"] = _now()
            self._jobs[job_id] = job
            self._write(job)
        paths = [Path(path) for path in job["source_files"]]
        output_dir = Path(job["output_dir"])
        profile_key = job["profile"]
        last_write = 0.0

        def on_progress(payload: dict) -> None:
            nonlocal last_write
            now = time.monotonic()
            if now - last_write < 0.75 and float(
                payload.get("overall_fraction", 0.0)
            ) < 1.0:
                return
            last_write = now
            self._update_progress(job_id, payload)

        try:
            (
                detection_config,
                association_config,
                violation_config,
                temporal_config,
                video_config,
            ) = build_configs(profile_key)
            detector = build_detector(profile_key)
            results, errors, model_load_seconds = process_videos(
                paths,
                output_dir,
                detection_config=detection_config,
                association_config=association_config,
                violation_config=violation_config,
                temporal_config=temporal_config,
                video_config=video_config,
                detector=detector,
                progress_callback=on_progress,
            )
            configuration = configuration_payload(profile_key)
            configuration["device"] = (
                results[0].performance.get("device")
                if results
                else detection_config.device
            )
            metadata = write_phase6_outputs(
                results,
                errors,
                configuration,
                output_dir,
                model_load_seconds=model_load_seconds,
            )
            if not results:
                status = "failed"
                error = "No videos could be processed."
            elif errors:
                status = "partial"
                error = f"{len(errors)} video(s) failed."
            else:
                status = "completed"
                error = ""
            summary_totals = metadata.get("totals", {})
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            errors = [{"path": "", "error": error}]
            summary_totals = {}
        with self._lock:
            job = self._jobs.get(job_id) or job
            job["status"] = status
            job["finished_utc"] = _now()
            job["error"] = error
            job["errors"] = errors
            job["progress"] = 1.0 if status in {"completed", "partial"} else job.get("progress", 0.0)
            job["totals"] = summary_totals
            job["result_run_id"] = (
                f"dashboard/runs/{job_id}"
                if status in {"completed", "partial"}
                else ""
            )
            self._jobs[job_id] = job
            self._write(job)
