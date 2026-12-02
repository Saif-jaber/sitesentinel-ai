"""Visualization helpers for Phase 4 worker-to-PPE associations."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.association.matcher import (
    STATUS_ASSOCIATED,
    STATUS_UNCERTAIN,
    ImageAssociationResult,
    WorkerAssociation,
)
from src.detection.pipeline import COLORS, make_side_by_side

WORKER_COLORS = [
    (0, 166, 166),
    (123, 44, 191),
    (255, 20, 147),
    (0, 128, 0),
    (139, 69, 19),
    (30, 144, 255),
    (128, 0, 128),
    (184, 134, 11),
    (0, 100, 0),
    (199, 21, 133),
    (70, 130, 180),
    (210, 105, 30),
]
UNASSOCIATED_COLOR = (120, 120, 120)
DUPLICATE_COLOR = (100, 100, 100)


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _worker_color(index: int) -> tuple[int, int, int]:
    return WORKER_COLORS[index % len(WORKER_COLORS)]


def _label_anchor(
    box: tuple[float, float, float, float],
    text_height: int,
    min_y: float = 0.0,
) -> tuple[float, float]:
    x1, y1, _, _ = box
    y = y1 - text_height - 3
    if y < min_y:
        y = y1 + 2
    if y < min_y:
        y = min_y
    return x1, y


def _label_text_color(fill: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
    return (20, 20, 20) if luminance > 165 else (255, 255, 255)


def _draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    fill: tuple[int, int, int],
    font,
    text_height: int,
    canvas_width: int,
) -> None:
    text_width = int(draw.textlength(text, font=font))
    x, y = xy
    x = max(0, min(float(canvas_width - text_width - 6), float(x)))
    draw.rectangle([x, y, x + text_width + 6, y + text_height], fill=fill)
    draw.text((x + 3, y + 1), text, fill=_label_text_color(fill), font=font)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    fill,
    width: int,
    dash: int = 8,
    gap: int = 5,
) -> None:
    import math

    x1, y1 = start
    x2, y2 = end
    length = math.dist(start, end)
    if length <= 0:
        return
    ux = (x2 - x1) / length
    uy = (y2 - y1) / length
    position = 0.0
    while position < length:
        segment_end = min(length, position + dash)
        draw.line(
            [
                (x1 + ux * position, y1 + uy * position),
                (x1 + ux * segment_end, y1 + uy * segment_end),
            ],
            fill=fill,
            width=width,
        )
        position += dash + gap


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    fill,
    width: int,
) -> None:
    x1, y1, x2, y2 = box
    _draw_dashed_line(draw, (x1, y1), (x2, y1), fill, width)
    _draw_dashed_line(draw, (x2, y1), (x2, y2), fill, width)
    _draw_dashed_line(draw, (x2, y2), (x1, y2), fill, width)
    _draw_dashed_line(draw, (x1, y2), (x1, y1), fill, width)


def _connection_anchor(worker: WorkerAssociation, class_name: str) -> tuple[float, float]:
    box = worker.box
    y_ratio = 0.50 if class_name == "vest" else 0.10
    return box.x1 + 0.5 * box.width, box.y1 + y_ratio * box.height


CLASS_ABBREVIATIONS = {"helmet": "hm", "head": "hd", "vest": "v"}


def _link_text(worker_id: str, detection, link) -> str:
    marker = "?" if link.status == STATUS_UNCERTAIN else ""
    score = f"{link.score:.2f}" if link.score is not None else "-"
    return f"{worker_id}{marker} {CLASS_ABBREVIATIONS[detection.class_name]} {score}"


def render_association(result: ImageAssociationResult) -> Image.Image:
    """Render worker IDs, associations, connections, and unassigned PPE."""
    with Image.open(result.image_path) as image:
        canvas = image.convert("RGB").copy()

    width, height = canvas.size
    font_size = max(10, min(18, int(round(min(width, height) / 55))))
    label_font = _font(font_size)
    header_font = _font(max(10, font_size))
    text_height = font_size + 4
    line_width = max(2, int(round(min(width, height) / 260)))
    worker_by_id = {worker.worker_id: worker for worker in result.workers}
    worker_index = {worker.worker_id: index for index, worker in enumerate(result.workers)}

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    for worker in result.workers:
        color = _worker_color(worker_index[worker.worker_id])
        for class_name in ("helmet", "head", "vest"):
            link = getattr(worker, class_name)
            if link.detection is None:
                continue
            detection_box = link.detection
            detection_center = (
                (detection_box.x1 + detection_box.x2) / 2,
                (detection_box.y1 + detection_box.y2) / 2,
            )
            start = _connection_anchor(worker, class_name)
            line_color = (*color, 165)
            if link.status == STATUS_UNCERTAIN:
                _draw_dashed_line(
                    overlay_draw,
                    start,
                    detection_center,
                    line_color,
                    max(2, line_width),
                )
            else:
                overlay_draw.line(
                    [start, detection_center],
                    fill=line_color,
                    width=max(2, line_width),
                )
            radius = max(3, line_width + 1)
            overlay_draw.ellipse(
                [
                    start[0] - radius,
                    start[1] - radius,
                    start[0] + radius,
                    start[1] + radius,
                ],
                fill=(*color, 210),
            )
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")

    header_h = max(50, 3 * text_height + 10)
    out = Image.new("RGB", (canvas.width, canvas.height + header_h), (248, 248, 248))
    out.paste(canvas, (0, header_h))
    draw = ImageDraw.Draw(out)
    header_draw = ImageDraw.Draw(out)

    unassigned = sum(1 for det in result.detections if det.assigned_worker_id is None)
    header_draw.text(
        (8, 3),
        f"worker candidates {len(result.workers)} | dup {len(result.duplicates)} | unassigned PPE {unassigned}",
        fill=(25, 25, 25),
        font=header_font,
    )
    class_parts = []
    for class_name in ("helmet", "head", "vest"):
        linked = [
            getattr(worker, class_name).status
            for worker in result.workers
            if getattr(worker, class_name).detection is not None
        ]
        associated = linked.count(STATUS_ASSOCIATED)
        uncertain = linked.count(STATUS_UNCERTAIN)
        class_parts.append(
            f"{CLASS_ABBREVIATIONS[class_name]} A{associated}/U{uncertain}"
        )
    header_draw.text(
        (8, 3 + text_height),
        " | ".join(class_parts),
        fill=(25, 25, 25),
        font=header_font,
    )
    header_draw.text(
        (8, 3 + 2 * text_height),
        f"hm=helmet hd=head v=vest | {result.image_path.name}",
        fill=(80, 80, 80),
        font=header_font,
    )

    for duplicate in result.duplicates:
        x1, y1, x2, y2 = duplicate.bbox
        y1 += header_h
        y2 += header_h
        _draw_dashed_rect(draw, (x1, y1, x2, y2), DUPLICATE_COLOR, max(1, line_width - 1))
        _draw_label(
            draw,
            _label_anchor((x1, y1, x2, y2), text_height, header_h + 1),
            f"dup {duplicate.person_detection_id}",
            DUPLICATE_COLOR,
            label_font,
            text_height,
            canvas.width,
        )

    for worker in result.workers:
        color = _worker_color(worker_index[worker.worker_id])
        x1, y1, x2, y2 = worker.box.to_list()
        draw.rectangle([x1, y1 + header_h, x2, y2 + header_h], outline=color, width=line_width + 1)
        _draw_label(
            draw,
            _label_anchor(
                (x1, y1 + header_h, x2, y2 + header_h),
                text_height,
                header_h + 1,
            ),
            f"{worker.worker_id} p{worker.person.confidence:.2f}",
            color,
            label_font,
            text_height,
            canvas.width,
        )

    for detection_record in result.detections:
        detection = detection_record.detection
        x1, y1, x2, y2 = detection_record.box.to_list()
        y1 += header_h
        y2 += header_h
        if detection_record.assigned_worker_id is None:
            color = UNASSOCIATED_COLOR
            text = (
                f"{CLASS_ABBREVIATIONS[detection.class_name]} "
                f"{detection.confidence:.2f}"
            )
        else:
            color = COLORS.get(detection.class_name, UNASSOCIATED_COLOR)
            worker = worker_by_id[detection_record.assigned_worker_id]
            link = getattr(worker, detection.class_name)
            text = _link_text(worker.worker_id, detection, link)
        if detection_record.status == STATUS_UNCERTAIN:
            _draw_dashed_rect(draw, (x1, y1, x2, y2), color, max(1, line_width - 1))
        else:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=max(1, line_width - 1))
        _draw_label(
            draw,
            _label_anchor((x1, y1, x2, y2), text_height, header_h + 1),
            text,
            color,
            label_font,
            text_height,
            width,
        )
    return out


def save_association_images(
    results: list[ImageAssociationResult],
    output_dir: Path,
    save_side_by_side: bool = True,
) -> dict[str, dict[str, str]]:
    from src.association.matcher import unique_stems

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
        annotated = render_association(result)
        annotated_path = annotated_dir / f"{stem}_association.jpg"
        annotated.save(annotated_path, quality=94)
        item = {"annotated": str(annotated_path)}
        if save_side_by_side:
            side_path = side_by_side_dir / f"{stem}_association_side_by_side.jpg"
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
