"""Minimal local dashboard API for uploads and annotated video playback."""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import cv2
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.config import dashboard_root
from src.dashboard.jobs import DuplicateJobError, JobManager, UploadValidationError
from src.video.io import VideoInputError, validate_video
from src.video.types import VIDEO_EXTENSIONS

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
MAX_UPLOAD_BYTES = int(
    os.environ.get("SITESENTINEL_MAX_UPLOAD_BYTES", 500 * 1024 * 1024)
)
MANAGER = JobManager(max_workers=1)
TRANSCODE_LOCK = threading.Lock()


def _safe_name(name: str) -> str:
    stem = Path(str(name)).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" .")
    return cleaned or "video.mp4"


def _safe_job_id(job_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", job_id) or ".." in job_id:
        raise KeyError(job_id)
    return job_id


def _job(job_id: str) -> dict:
    return MANAGER.get(_safe_job_id(job_id))


def _summary_row(job: dict) -> dict:
    path = Path(job["output_dir"]) / "summary.csv"
    if not path.is_file():
        return {}
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            return next(csv.DictReader(handle), {})
    except (OSError, csv.Error):
        return {}


def _annotated_source(job: dict) -> Path | None:
    output_dir = Path(job["output_dir"])
    row = _summary_row(job)
    candidates: list[Path] = []
    if row.get("annotated_video"):
        candidates.append(Path(str(row["annotated_video"])))
    candidates.extend(sorted(output_dir.glob("*/annotated.mp4")))
    candidates.append(output_dir / "annotated.mp4")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _is_browser_video(path: Path) -> bool:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(
            4, "little", signed=False
        )
        return fourcc.lower() in {b"avc1", b"h264"}
    finally:
        capture.release()


def _web_video(job: dict) -> Path | None:
    source = _annotated_source(job)
    if source is None:
        return None
    if _is_browser_video(source):
        return source
    target = source.parent / "annotated-web.mp4"
    if target.is_file() and target.stat().st_size > 0:
        return target
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return source
    with TRANSCODE_LOCK:
        if target.is_file() and target.stat().st_size > 0:
            return target
        temp = source.parent / "annotated-web.tmp.mp4"
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-movflags",
            "+faststart",
            str(temp),
        ]
        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                timeout=900,
            )
            temp.replace(target)
            return target
        except (OSError, subprocess.SubprocessError):
            temp.unlink(missing_ok=True)
            return source


def _number(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _integer(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _clock(seconds: float) -> str:
    safe = max(0, int(seconds))
    return f"{safe // 60:02d}:{safe % 60:02d}"


def _alert_label(value: str) -> str:
    text = str(value or "").replace("POTENTIAL_", "").replace("_", " ").strip()
    return text.title() if text else "Potential alert"


def _track_stats(job: dict) -> dict[str, int]:
    output_dir = Path(job["output_dir"])
    candidates = [output_dir / "tracks.csv"]
    candidates.extend(sorted(output_dir.glob("*/tracks.csv")))
    path = next((item for item in candidates if item.is_file()), None)
    stats = {"total": 0, "potential": 0, "uncertain": 0, "compliant": 0}
    if path is None:
        return stats
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                stats["total"] += 1
                status = str(row.get("last_temporal_status") or "").upper()
                potential = _integer(row.get("potential_observations"))
                uncertain = _integer(row.get("uncertain_observations"))
                if status == "TEMPORALLY_PERSISTENT_POTENTIAL" or potential > 0:
                    stats["potential"] += 1
                elif (
                    status in {"INSUFFICIENT_EVIDENCE", "UNCERTAIN"}
                    or uncertain > 0
                ):
                    stats["uncertain"] += 1
                elif status in {"COMPLIANT", "NO_CURRENT_POTENTIAL"}:
                    stats["compliant"] += 1
                else:
                    stats["uncertain"] += 1
    except (OSError, csv.Error):
        return {"total": 0, "potential": 0, "uncertain": 0, "compliant": 0}
    return stats


def _alerts(job: dict) -> list[dict]:
    path = Path(job["output_dir"]) / "alerts.csv"
    if not path.is_file():
        return []
    alerts: list[dict] = []
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                start = _number(row.get("start_time_seconds"))
                types = [
                    item
                    for item in str(row.get("potential_types") or "").split(";")
                    if item.strip()
                ]
                label = ", ".join(_alert_label(item) for item in types)
                alerts.append(
                    {
                        "id": str(row.get("alert_id") or ""),
                        "type": label or "Potential alert",
                        "time": _clock(start),
                        "timeSeconds": start,
                        "trackId": str(row.get("track_id") or ""),
                        "workerIds": str(row.get("worker_ids") or ""),
                        "observations": _integer(row.get("observations")),
                        "potentialObservations": _integer(
                            row.get("potential_observations")
                        ),
                    }
                )
    except (OSError, csv.Error):
        return []
    alerts.sort(key=lambda alert: alert["timeSeconds"])
    return alerts


def _video_payload(job: dict) -> dict:
    row = _summary_row(job)
    status = str(job.get("status", "queued"))
    job_id = str(job["job_id"])
    names = list(job.get("video_names") or [])
    source = row.get("video") or (names[0] if names else "video")
    name = Path(str(source)).name
    annotated = _annotated_source(job)
    ready = status in {"completed", "partial"} and annotated is not None
    alerts = _alerts(job) if ready else []
    track_stats = _track_stats(job) if ready else {
        "total": 0,
        "potential": 0,
        "uncertain": 0,
        "compliant": 0,
    }
    tracks = track_stats["total"] or _integer(row.get("tracks"))
    return {
        "id": job_id,
        "label": "",
        "name": name,
        "status": status,
        "progress": max(0.0, min(1.0, _number(job.get("progress")))),
        "processedFrames": _integer(job.get("processed_frames")),
        "sourceFrames": _integer(job.get("source_frames")),
        "duration": _number(row.get("duration_seconds")),
        "tracks": tracks,
        "potentialTracks": track_stats["potential"],
        "uncertainTracks": track_stats["uncertain"],
        "compliantTracks": track_stats["compliant"],
        "alerts": _integer(row.get("alerts")) if row else len(alerts),
        "alertsList": alerts,
        "videoUrl": f"/api/jobs/{job_id}/video" if ready else None,
        "error": str(job.get("error") or ""),
        "createdAt": str(job.get("created_utc") or ""),
    }


async def list_videos(request):
    jobs = sorted(
        MANAGER.list_jobs(),
        key=lambda job: (job.get("created_utc") or "", job.get("job_id") or ""),
    )
    videos: list[dict] = []
    for job in jobs:
        video = _video_payload(job)
        if (
            video["status"] in {"completed", "partial"}
            and video["videoUrl"] is None
        ):
            continue
        videos.append(video)
    for index, video in enumerate(videos, 1):
        video["label"] = f"vid{index}"
    return JSONResponse({"videos": videos})


async def upload_video(request):
    try:
        form = await request.form()
    except Exception as exc:
        return JSONResponse({"error": f"Invalid upload: {exc}"}, status_code=400)
    upload = form.get("video")
    if isinstance(upload, list):
        upload = upload[0] if upload else None
    if upload is None:
        return JSONResponse({"error": "Choose a video file."}, status_code=400)

    filename = _safe_name(getattr(upload, "filename", "video.mp4"))
    extension = Path(filename).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        await upload.close()
        return JSONResponse(
            {"error": "Unsupported video format. Use MP4, MOV, AVI, MKV, or WebM."},
            status_code=400,
        )

    batch_dir = dashboard_root() / "uploads" / uuid.uuid4().hex[:12]
    batch_dir.mkdir(parents=True, exist_ok=False)
    path = batch_dir / filename
    total = 0
    try:
        with path.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("Video is larger than the upload limit.")
                handle.write(chunk)
        metadata = validate_video(path)
        if metadata.duration_seconds <= 0:
            raise ValueError("Video duration could not be determined.")
        job_id = MANAGER.submit([path], "production")
    except DuplicateJobError as exc:
        shutil.rmtree(batch_dir, ignore_errors=True)
        return JSONResponse({"error": str(exc)}, status_code=409)
    except (UploadValidationError, VideoInputError, ValueError, OSError) as exc:
        shutil.rmtree(batch_dir, ignore_errors=True)
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        shutil.rmtree(batch_dir, ignore_errors=True)
        return JSONResponse(
            {"error": f"Could not start inference: {exc}"},
            status_code=500,
        )
    finally:
        await upload.close()
    return JSONResponse({"jobId": job_id}, status_code=202)


async def delete_video(request):
    try:
        job_id = _safe_job_id(request.path_params["job_id"])
        MANAGER.delete(job_id)
    except KeyError:
        return JSONResponse({"error": "Video not found."}, status_code=404)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except OSError as exc:
        return JSONResponse(
            {"error": f"Could not delete the video: {exc}"},
            status_code=500,
        )
    return JSONResponse({"deleted": job_id})


async def serve_video(request):
    try:
        job = _job(request.path_params["job_id"])
    except KeyError:
        return JSONResponse({"error": "Video not found."}, status_code=404)
    path = _web_video(job)
    if path is None:
        return JSONResponse({"error": "Annotated video is not ready."}, status_code=404)
    return FileResponse(path, media_type="video/mp4")


async def homepage(request):
    index = FRONTEND_DIST / "index.html"
    if index.is_file():
        return FileResponse(index)
    return HTMLResponse(
        "<h1>PPE Guard API</h1>"
        "<p>Build the frontend with <code>npm run build</code> in "
        "<code>frontend</code>, then restart this server.</p>",
        status_code=200,
    )


routes = [
    Route("/api/videos", list_videos),
    Route("/api/upload", upload_video, methods=["POST"]),
    Route("/api/jobs/{job_id}", delete_video, methods=["DELETE"]),
    Route("/api/jobs/{job_id}/video", serve_video),
]
if FRONTEND_DIST.is_dir():
    routes.append(
        Mount(
            "/",
            app=StaticFiles(directory=str(FRONTEND_DIST), html=True),
            name="frontend",
        )
    )
else:
    routes.append(Route("/", homepage))

app = Starlette(
    routes=routes,
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=[
                "http://127.0.0.1:4173",
                "http://localhost:4173",
                "http://127.0.0.1:5173",
                "http://localhost:5173",
            ],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ],
)


def main() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("SITESENTINEL_HOST", "127.0.0.1"),
        port=int(os.environ.get("SITESENTINEL_PORT", "8000")),
        log_level="info",
    )


if __name__ == "__main__":
    main()
