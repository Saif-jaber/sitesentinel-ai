"""Visualization helpers for Phase 5 worker safety assessments."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from src.association.matcher import STATUS_UNCERTAIN, unique_stems
from src.association.visualization import (
    _draw_dashed_line,
    _draw_dashed_rect,
    _draw_label,
    _font,
    _label_anchor,
)
from src.detection.pipeline import COLORS, make_side_by_side
from src.violation.inference import (
    ITEM_POTENTIAL_MISSING,
    ITEM_PRESENT,
    ITEM_UNCERTAIN,
    OVERALL_COMPLIANT,
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_STATUSES,
    OVERALL_UNCERTAIN,
    ImageViolationResult,
    WorkerViolationAssessment,
)

STATUS_COLORS = {
    OVERALL_COMPLIANT: (21, 128, 61),
    OVERALL_MISSING_HELMET: (194, 65, 12),
    OVERALL_MISSING_VEST: (126, 34, 206),
    OVERALL_MISSING_BOTH: (185, 28, 28),
    OVERALL_UNCERTAIN: (161, 98, 7),
}

STATUS_LABELS = {
    OVERALL_COMPLIANT: "COMPLIANT",
    OVERALL_MISSING_HELMET: "POT-MISS HELMET",
    OVERALL_MISSING_VEST: "POT-MISS VEST",
    OVERALL_MISSING_BOTH: "POT-MISS BOTH",
    OVERALL_UNCERTAIN: "UNCERTAIN",
}

ITEM_ABBREVIATIONS = {
    ITEM_PRESENT: "P",
    ITEM_POTENTIAL_MISSING: "M",
    ITEM_UNCERTAIN: "U",
}

CLASS_ABBREVIATIONS = {"helmet": "hm", "head": "hd", "vest": "v"}


def _connection_anchor(worker: WorkerViolationAssessment, class_name: str) -> tuple[float, float]:
    x1, y1, x2, y2 = worker.person_bbox
    y_ratio = 0.50 if class_name == "vest" else 0.10
    return (x1 + x2) / 2.0, y1 + y_ratio * (y2 - y1)


def _draw_link(
    overlay_draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    box: list[float],
    color: tuple[int, int, int],
    status: str | None,
    line_width: int,
) -> None:
    end = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    if status == STATUS_UNCERTAIN:
        _draw_dashed_line(
            overlay_draw,
            start,
            end,
            (*color, 170),
            max(2, line_width),
        )
    else:
        overlay_draw.line(
            [start, end], fill=(*color, 170), width=max(2, line_width)
        )


def _draw_links(
    overlay_draw: ImageDraw.ImageDraw,
    result: ImageViolationResult,
    line_width: int,
) -> None:
    for worker in result.workers:
        if worker.helmet.linked_detection_id and worker.helmet.evidence_bbox is not None:
            _draw_link(
                overlay_draw,
                _connection_anchor(worker, "helmet"),
                worker.helmet.evidence_bbox,
                COLORS["helmet"],
                worker.helmet.linked_association_status,
                line_width,
            )
        if worker.head_detection_id and worker.head_bbox is not None:
            _draw_link(
                overlay_draw,
                _connection_anchor(worker, "head"),
                worker.head_bbox,
                COLORS["head"],
                worker.head_association_status,
                line_width,
            )
        if worker.vest.linked_detection_id and worker.vest.evidence_bbox is not None:
            _draw_link(
                overlay_draw,
                _connection_anchor(worker, "vest"),
                worker.vest.evidence_bbox,
                COLORS["vest"],
                worker.vest.linked_association_status,
                line_width,
            )


def _draw_ppe_boxes(
    draw: ImageDraw.ImageDraw,
    result: ImageViolationResult,
    header_h: int,
    label_font,
    text_height: int,
    line_width: int,
    canvas_width: int,
) -> None:
    seen: set[tuple[str, str]] = set()
    for worker in result.workers:
        items = (
            ("helmet", worker.helmet),
            ("vest", worker.vest),
        )
        for class_name, item in items:
            detection_id = item.linked_detection_id
            if not detection_id or item.evidence_bbox is None:
                continue
            key = (class_name, detection_id)
            if key in seen:
                continue
            seen.add(key)
            x1, y1, x2, y2 = item.evidence_bbox
            y1 += header_h
            y2 += header_h
            color = COLORS[class_name]
            marker = "?" if item.linked_association_status == STATUS_UNCERTAIN else ""
            score = (
                f" a{item.linked_association_score:.2f}"
                if item.linked_association_score is not None
                else ""
            )
            text = f"{worker.worker_id}{marker} {CLASS_ABBREVIATIONS[class_name]}"
            if item.linked_detection_confidence is not None:
                text += f" {item.linked_detection_confidence:.2f}{score}"
            if item.linked_association_status == STATUS_UNCERTAIN:
                _draw_dashed_rect(
                    draw,
                    (x1, y1, x2, y2),
                    color,
                    max(1, line_width - 1),
                )
            else:
                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline=color,
                    width=max(1, line_width - 1),
                )
            _draw_label(
                draw,
                _label_anchor((x1, y1, x2, y2), text_height, header_h + 1),
                text,
                color,
                label_font,
                text_height,
                canvas_width,
            )

        if worker.head_detection_id and worker.head_bbox is not None:
            key = ("head", worker.head_detection_id)
            if key in seen:
                continue
            seen.add(key)
            x1, y1, x2, y2 = worker.head_bbox
            y1 += header_h
            y2 += header_h
            color = COLORS["head"]
            marker = "?" if worker.head_association_status == STATUS_UNCERTAIN else ""
            score = (
                f" a{worker.head_association_score:.2f}"
                if worker.head_association_score is not None
                else ""
            )
            text = f"{worker.worker_id}{marker} hd"
            if worker.head_detection_confidence is not None:
                text += f" {worker.head_detection_confidence:.2f}{score}"
            if worker.head_association_status == STATUS_UNCERTAIN:
                _draw_dashed_rect(
                    draw,
                    (x1, y1, x2, y2),
                    color,
                    max(1, line_width - 1),
                )
            else:
                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline=color,
                    width=max(1, line_width - 1),
                )
            _draw_label(
                draw,
                _label_anchor((x1, y1, x2, y2), text_height, header_h + 1),
                text,
                color,
                label_font,
                text_height,
                canvas_width,
            )


def render_violation_assessment(result: ImageViolationResult) -> Image.Image:
    """Render worker-level safety statuses and supporting PPE detections."""
    with Image.open(result.image_path) as image:
        canvas = image.convert("RGB").copy()

    width, height = canvas.size
    font_size = max(10, min(18, int(round(min(width, height) / 55))))
    label_font = _font(font_size)
    header_font = _font(max(10, font_size))
    text_height = font_size + 4
    line_width = max(2, int(round(min(width, height) / 260)))

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    _draw_links(overlay_draw, result, line_width)
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")

    header_h = max(64, 4 * text_height + 12)
    out = Image.new("RGB", (canvas.width, canvas.height + header_h), (248, 248, 248))
    out.paste(canvas, (0, header_h))
    draw = ImageDraw.Draw(out)

    counts = {status: result.count_status(status) for status in OVERALL_STATUSES}
    header_lines = [
        (
            f"Phase 5 safety | C {counts[OVERALL_COMPLIANT]} | "
            f"HELMET {counts[OVERALL_MISSING_HELMET]} | "
            f"VEST {counts[OVERALL_MISSING_VEST]} | "
            f"BOTH {counts[OVERALL_MISSING_BOTH]} | "
            f"UNCERTAIN {counts[OVERALL_UNCERTAIN]}"
        ),
        (
            "P=present M=potential violation U=uncertain | "
            "solid=associated dashed=uncertain | ! = potential violation"
        ),
        (
            "Workers are image-level candidates; COMPLIANT is not an absolute "
            "safety claim."
        ),
        f"{result.image_path.name}",
    ]
    for index, text in enumerate(header_lines):
        draw.text(
            (8, 3 + index * text_height),
            text,
            fill=(25, 25, 25) if index < 2 else (80, 80, 80),
            font=header_font,
        )

    for worker in result.workers:
        color = STATUS_COLORS[worker.overall_status]
        x1, y1, x2, y2 = worker.person_bbox
        y1 += header_h
        y2 += header_h
        if worker.overall_status == OVERALL_UNCERTAIN:
            _draw_dashed_rect(draw, (x1, y1, x2, y2), color, line_width + 1)
        else:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width + 1)

        label = (
            f"{worker.worker_id} {STATUS_LABELS[worker.overall_status]} "
            f"[h:{ITEM_ABBREVIATIONS[worker.helmet.status]} "
            f"v:{ITEM_ABBREVIATIONS[worker.vest.status]}]"
        )
        _draw_label(
            draw,
            _label_anchor((x1, y1, x2, y2), text_height, header_h + 1),
            label,
            color,
            label_font,
            text_height,
            width,
        )

        if worker.overall_status in (
            OVERALL_MISSING_HELMET,
            OVERALL_MISSING_BOTH,
        ):
            _draw_label(
                draw,
                (x2 + 3, y1 + 2),
                "! helmet",
                STATUS_COLORS[OVERALL_MISSING_HELMET],
                label_font,
                text_height,
                width,
            )
        if worker.overall_status in (
            OVERALL_MISSING_VEST,
            OVERALL_MISSING_BOTH,
        ):
            torso_y = y1 + 0.55 * (y2 - y1)
            _draw_label(
                draw,
                (x1 + 3, torso_y),
                "! vest",
                STATUS_COLORS[OVERALL_MISSING_VEST],
                label_font,
                text_height,
                width,
            )

    _draw_ppe_boxes(
        draw,
        result,
        header_h,
        label_font,
        text_height,
        line_width,
        width,
    )
    return out


def save_violation_images(
    results: list[ImageViolationResult],
    output_dir: Path,
    save_side_by_side: bool = True,
) -> dict[str, dict[str, str]]:
    output_dir = Path(output_dir)
    annotated_dir = output_dir / "annotated"
    side_by_side_dir = output_dir / "side_by_side"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    if save_side_by_side:
        side_by_side_dir.mkdir(parents=True, exist_ok=True)
    stems = unique_stems(result.image_path for result in results)
    paths: dict[str, dict[str, str]] = {}
    for result in results:
        stem = stems[result.image_path]
        annotated = render_violation_assessment(result)
        annotated_path = annotated_dir / f"{stem}_violations.jpg"
        annotated.save(annotated_path, quality=94)
        item = {"annotated": str(annotated_path)}
        if save_side_by_side:
            side_path = side_by_side_dir / f"{stem}_violations_side_by_side.jpg"
            with Image.open(result.image_path) as image:
                header_h = max(34, annotated.height - image.height)
            make_side_by_side(
                result.image_path,
                annotated,
                side_path,
                header_h=header_h,
            )
            item["side_by_side"] = str(side_path)
        paths[str(result.image_path)] = item
    return paths
