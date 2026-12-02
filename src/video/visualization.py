"""Annotated video frame rendering for Phase 6."""

from __future__ import annotations

import cv2
import numpy as np

from src.video.types import (
    TEMPORAL_FRAME_LEVEL_POTENTIAL,
    TEMPORAL_INSUFFICIENT_EVIDENCE,
    TEMPORAL_NO_CURRENT_POTENTIAL,
    TEMPORAL_PERSISTENT_POTENTIAL,
    VideoFrameResult,
)

PPE_COLORS_BGR = {
    "helmet": (38, 38, 220),
    "head": (11, 158, 245),
    "vest": (235, 99, 37),
}

TEMPORAL_COLORS_BGR = {
    TEMPORAL_NO_CURRENT_POTENTIAL: (75, 180, 60),
    TEMPORAL_FRAME_LEVEL_POTENTIAL: (0, 145, 255),
    TEMPORAL_PERSISTENT_POTENTIAL: (0, 0, 230),
    TEMPORAL_INSUFFICIENT_EVIDENCE: (0, 175, 225),
}

TEMPORAL_LABELS = {
    TEMPORAL_NO_CURRENT_POTENTIAL: "NO POT",
    TEMPORAL_FRAME_LEVEL_POTENTIAL: "FRAME POT",
    TEMPORAL_PERSISTENT_POTENTIAL: "PERSIST",
    TEMPORAL_INSUFFICIENT_EVIDENCE: "UNCERTAIN",
}

ITEM_ABBREVIATIONS = {"PRESENT": "P", "POTENTIAL_MISSING": "M", "UNCERTAIN": "U"}

PANEL_BACKGROUND = (28, 28, 28)
PANEL_TEXT = (235, 235, 235)
PANEL_MUTED = (185, 185, 185)
HEADER_HEIGHT = 58
ROW_HEIGHT = 22


def _fit_scale(
    text: str,
    max_width: int,
    font_scale: float,
    thickness: int,
) -> float:
    scale = max(0.26, float(font_scale))
    while scale > 0.26:
        (text_width, _), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            thickness,
        )
        if text_width <= max_width:
            break
        scale -= 0.02
    return scale


def _put_tag(
    image,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
    min_top: int,
) -> None:
    height, width = image.shape[:2]
    text = str(text)
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
    )
    x = max(2, min(x, max(2, width - text_width - 8)))
    box_top = max(min_top, y - text_height - baseline - 6)
    box_bottom = min(height - 1, box_top + text_height + baseline + 6)
    cv2.rectangle(
        image,
        (x, box_top),
        (min(width - 1, x + text_width + 8), box_bottom),
        color,
        -1,
    )
    cv2.putText(
        image,
        text,
        (x + 4, box_top + text_height + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _panel_width(frame_width: int) -> int:
    if frame_width < 320:
        return 0
    return min(250, max(210, int(round(frame_width * 0.46))))


def _sort_key(worker: dict) -> tuple:
    temporal = worker.get("temporal", {})
    status = temporal.get("temporal_status")
    return (
        0 if temporal.get("alert_active") else 1,
        0 if status == TEMPORAL_PERSISTENT_POTENTIAL else 1,
        int(worker.get("track_id") or 0),
        str(worker.get("worker_id", "")),
    )


def draw_frame_annotation(
    frame,
    frame_result: VideoFrameResult,
    video_name: str,
    source_fps: float,
):
    frame_height, frame_width = frame.shape[:2]
    panel_width = _panel_width(frame_width)
    canvas = np.zeros(
        (frame_height, frame_width + panel_width, 3),
        dtype=frame.dtype,
    )
    canvas[:, :frame_width] = frame
    if panel_width:
        canvas[:, frame_width:] = PANEL_BACKGROUND
        cv2.line(
            canvas,
            (frame_width, 0),
            (frame_width, frame_height - 1),
            (70, 70, 70),
            1,
        )

    font_scale = max(0.42, min(0.78, frame_width / 1350.0))
    thickness = max(1, int(round(frame_width / 900.0)))
    box_thickness = max(2, thickness + 1)
    persistent_count = sum(
        1
        for worker in frame_result.workers
        if worker.get("temporal", {}).get("temporal_status")
        == TEMPORAL_PERSISTENT_POTENTIAL
    )
    track_count = len(frame_result.workers)
    label_min_top = HEADER_HEIGHT + 2

    for worker in frame_result.workers:
        temporal = worker.get("temporal", {})
        temporal_status = temporal.get(
            "temporal_status", TEMPORAL_INSUFFICIENT_EVIDENCE
        )
        color = TEMPORAL_COLORS_BGR.get(temporal_status, (160, 160, 160))
        bbox = worker.get("person_bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
        x1 = max(0, min(frame_width - 1, x1))
        y1 = max(0, min(frame_height - 1, y1))
        x2 = max(0, min(frame_width - 1, x2))
        y2 = max(0, min(frame_height - 1, y2))
        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            color,
            box_thickness,
        )
        track_id = worker.get("track_id")
        track_text = f"T{track_id}" if track_id is not None else "T--"
        _put_tag(
            canvas,
            track_text,
            x1,
            y1,
            color,
            max(0.28, font_scale - 0.08),
            thickness,
            label_min_top,
        )

    for detection in frame_result.ppe_detections:
        class_name = detection.get("class_name", "")
        bbox = detection.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
        x1 = max(0, min(frame_width - 1, x1))
        y1 = max(0, min(frame_height - 1, y1))
        x2 = max(0, min(frame_width - 1, x2))
        y2 = max(0, min(frame_height - 1, y2))
        color = PPE_COLORS_BGR.get(class_name, (140, 140, 140))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, thickness))

    header = canvas.copy()
    cv2.rectangle(
        header,
        (0, 0),
        (canvas.shape[1] - 1, HEADER_HEIGHT),
        (20, 20, 20),
        -1,
    )
    cv2.addWeighted(header, 0.95, canvas, 0.05, 0, canvas)

    first_line = (
        f"Phase 6 | frame {frame_result.frame_index} | "
        f"t={frame_result.timestamp_seconds:.2f}s | "
        f"tracks {track_count} | persistent {persistent_count}"
    )
    first_scale = _fit_scale(
        first_line,
        frame_width - 16,
        font_scale,
        thickness,
    )
    cv2.putText(
        canvas,
        first_line,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        first_scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )
    simulated_tag = "SIMULATED | " if video_name.startswith("sim_") else ""
    second_line = (
        f"{simulated_tag}{video_name} | {source_fps:.2f} fps | "
        "IDs are not identities"
    )
    second_scale = _fit_scale(
        second_line,
        frame_width - 16,
        max(0.34, font_scale - 0.08),
        max(1, thickness - 1),
    )
    cv2.putText(
        canvas,
        second_line,
        (8, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        second_scale,
        (200, 200, 200),
        max(1, thickness - 1),
        cv2.LINE_AA,
    )

    if panel_width:
        panel_x = frame_width + 10
        cv2.putText(
            canvas,
            "TRACK STATUS",
            (panel_x, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            PANEL_TEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "h/v: P present M potential U uncertain",
            (panel_x, 41),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            PANEL_MUTED,
            1,
            cv2.LINE_AA,
        )
        workers = sorted(frame_result.workers, key=_sort_key)
        max_rows = max(0, (frame_height - HEADER_HEIGHT - 14) // ROW_HEIGHT)
        row_y = HEADER_HEIGHT + 18
        visible = workers[:max_rows]
        for worker in visible:
            temporal = worker.get("temporal", {})
            status = temporal.get(
                "temporal_status", TEMPORAL_INSUFFICIENT_EVIDENCE
            )
            color = TEMPORAL_COLORS_BGR.get(status, (160, 160, 160))
            track_id = worker.get("track_id")
            track_text = f"T{track_id}" if track_id is not None else "T--"
            helmet_status = worker.get("helmet", {}).get("status", "UNCERTAIN")
            vest_status = worker.get("vest", {}).get("status", "UNCERTAIN")
            prefix = "! " if temporal.get("alert_active") else ""
            row_text = (
                f"{prefix}{track_text} {TEMPORAL_LABELS.get(status, status)} "
                f"h:{ITEM_ABBREVIATIONS.get(helmet_status, '?')} "
                f"v:{ITEM_ABBREVIATIONS.get(vest_status, '?')}"
            )
            cv2.rectangle(
                canvas,
                (panel_x, row_y - 11),
                (panel_x + 9, row_y + 1),
                color,
                -1,
            )
            row_scale = _fit_scale(
                row_text,
                panel_width - 36,
                0.36,
                1,
            )
            cv2.putText(
                canvas,
                row_text,
                (panel_x + 16, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                row_scale,
                PANEL_TEXT,
                1,
                cv2.LINE_AA,
            )
            row_y += ROW_HEIGHT
        remaining = len(workers) - len(visible)
        if remaining > 0:
            cv2.putText(
                canvas,
                f"+{remaining} more tracks",
                (panel_x, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                PANEL_MUTED,
                1,
                cv2.LINE_AA,
            )

    return canvas
