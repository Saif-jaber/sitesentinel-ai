"""Video input validation and frame helpers for Phase 6."""

from __future__ import annotations

from pathlib import Path

import cv2

from src.video.types import VIDEO_EXTENSIONS, VideoMetadata


class VideoInputError(Exception):
    """Base exception for unreadable or unsupported video input."""


class UnsupportedVideoError(VideoInputError):
    """Raised when a video extension is not supported."""


class InvalidVideoError(VideoInputError):
    """Raised when OpenCV cannot open or read a video."""


def validate_video(path: Path | str) -> VideoMetadata:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    if not path.is_file():
        raise VideoInputError(f"Video path is not a file: {path}")
    extension = path.suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise UnsupportedVideoError(
            f"Unsupported video extension '{path.suffix}' for {path}. "
            f"Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}"
        )

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise InvalidVideoError(f"OpenCV could not open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise InvalidVideoError(
                f"Video has invalid dimensions {width}x{height}: {path}"
            )
        if fps <= 0:
            raise InvalidVideoError(f"Video reports invalid FPS {fps}: {path}")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise InvalidVideoError(f"Video's first frame could not be read: {path}")
        if frame_count < 0:
            frame_count = 0
        duration = frame_count / fps if frame_count > 0 else 0.0
        return VideoMetadata(
            path=path,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration_seconds=duration,
            extension=extension,
        )
    finally:
        capture.release()


def resize_frame(frame, target_width: int):
    if target_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width == target_width:
        return frame
    target_height = max(1, int(round(height * target_width / width)))
    return cv2.resize(
        frame,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA if target_width < width else cv2.INTER_LINEAR,
    )


def open_video_writer(path: Path, fps: float, width: int, height: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, float(fps)),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        writer.release()
        raise InvalidVideoError(f"Could not create annotated video writer: {path}")
    return writer
