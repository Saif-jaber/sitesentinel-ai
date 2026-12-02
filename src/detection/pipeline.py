"""Independent person and PPE detection pipeline for SiteSentinel AI (Phase 3).

The pipeline loads two independent YOLO detectors:

* a pretrained COCO detector restricted to the ``person`` class (class 0);
* the existing custom PPE checkpoint with classes ``helmet``, ``head``, ``vest``.

It does not associate people with PPE, infer missing equipment, track objects,
or process video. Each detector runs independently and its boxes are only
overlaid on the same image for visualization.
"""

from __future__ import annotations

import csv
import json
import shutil
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PERSON_MODEL = PROJECT_ROOT / "yolov8n.pt"
DEFAULT_PPE_MODEL = PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe_clean" / "weights" / "best.pt"

COCO_PERSON_CLASS_ID = 0
PPE_CLASS_NAMES = {0: "helmet", 1: "head", 2: "vest"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

COLORS = {
    "person": (34, 197, 94),
    "helmet": (220, 38, 38),
    "head": (245, 158, 11),
    "vest": (37, 99, 235),
}


class DetectionError(Exception):
    """Base exception for detection pipeline errors."""


class ModelLoadError(DetectionError):
    """Raised when a detector cannot be loaded or has an unexpected class map."""


class InvalidImageError(DetectionError):
    """Raised when an image path is not a readable image."""


class UnsupportedImageError(DetectionError):
    """Raised when an image has an unsupported file extension."""


@dataclass
class DetectionConfig:
    person_model: Path = DEFAULT_PERSON_MODEL
    ppe_model: Path = DEFAULT_PPE_MODEL
    person_conf: float = 0.35
    ppe_conf: float = 0.25
    person_iou: float = 0.70
    ppe_iou: float = 0.70
    imgsz: int = 640
    person_imgsz: int | None = None
    ppe_imgsz: int | None = None
    device: str = "auto"
    batch_size: int = 8

    def __post_init__(self) -> None:
        self.person_model = Path(self.person_model)
        self.ppe_model = Path(self.ppe_model)
        for name in ("person_conf", "ppe_conf", "person_iou", "ppe_iou"):
            value = float(getattr(self, name))
            if name.endswith("conf") and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
            if name.endswith("iou") and not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {value}")
            setattr(self, name, value)
        if self.imgsz <= 0:
            raise ValueError(f"imgsz must be positive, got {self.imgsz}")
        self.person_imgsz = int(
            self.imgsz if self.person_imgsz is None else self.person_imgsz
        )
        self.ppe_imgsz = int(
            self.imgsz if self.ppe_imgsz is None else self.ppe_imgsz
        )
        if self.person_imgsz <= 0:
            raise ValueError(
                f"person_imgsz must be positive, got {self.person_imgsz}"
            )
        if self.ppe_imgsz <= 0:
            raise ValueError(f"ppe_imgsz must be positive, got {self.ppe_imgsz}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")


@dataclass
class Detection:
    detector: str
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None
    partial_candidate: bool = False
    recovery_candidate: bool = False

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict:
        payload = {
            "detector": self.detector,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 6),
            "x1": round(float(self.x1), 2),
            "y1": round(float(self.y1), 2),
            "x2": round(float(self.x2), 2),
            "y2": round(float(self.y2), 2),
            "width": round(float(self.width), 2),
            "height": round(float(self.height), 2),
            "area": round(float(self.area), 2),
        }
        if self.track_id is not None:
            payload["track_id"] = int(self.track_id)
        if self.partial_candidate:
            payload["partial_candidate"] = True
        if self.recovery_candidate:
            payload["recovery_candidate"] = True
        return payload


@dataclass
class ImageDetectionResult:
    image_path: Path
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)

    @property
    def person_count(self) -> int:
        return sum(1 for det in self.detections if det.detector == "person_coco")

    def ppe_count(self, class_name: str) -> int:
        return sum(
            1
            for det in self.detections
            if det.detector == "ppe_custom" and det.class_name == class_name
        )

    def counts(self) -> dict[str, int]:
        return {
            "person": self.person_count,
            "helmet": self.ppe_count("helmet"),
            "head": self.ppe_count("head"),
            "vest": self.ppe_count("vest"),
        }

    def to_dict(self) -> dict:
        return {
            "image": str(self.image_path),
            "width": self.width,
            "height": self.height,
            "counts": self.counts(),
            "detections": [det.to_dict() for det in self.detections],
        }


def resolve_device(requested: str = "auto") -> str:
    """Return a usable Ultralytics device string, falling back to CPU safely."""
    requested = str(requested).strip().lower()
    cuda_available = torch.cuda.is_available()

    if requested in {"", "auto"}:
        return "cuda:0" if cuda_available else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda"):
        if not cuda_available:
            warnings.warn(
                f"CUDA device '{requested}' requested but CUDA is unavailable; falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "cpu"
        return requested if ":" in requested else "cuda:0"
    if requested.isdigit():
        if not cuda_available:
            warnings.warn(
                f"GPU device '{requested}' requested but CUDA is unavailable; falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "cpu"
        index = int(requested)
        if index >= torch.cuda.device_count():
            warnings.warn(
                f"GPU device {index} is not visible; falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "cpu"
        return f"cuda:{index}"
    raise ValueError(f"Unsupported device '{requested}'. Use 'auto', 'cpu', 'cuda', or a GPU index.")


def validate_image(path: Path) -> tuple[int, int]:
    """Validate an image path and return its (width, height)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if not path.is_file():
        raise InvalidImageError(f"Image path is not a file: {path}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise UnsupportedImageError(
            f"Unsupported image extension '{path.suffix}' for {path}. "
            f"Supported: {', '.join(sorted(IMAGE_EXTENSIONS))}"
        )
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except Exception as exc:
        raise InvalidImageError(f"Could not read image {path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise InvalidImageError(f"Image has invalid dimensions {width}x{height}: {path}")
    return width, height


def _load_detector(path: Path, label: str) -> YOLO:
    if not path.exists():
        raise ModelLoadError(f"{label} model not found: {path}")
    if not path.is_file():
        raise ModelLoadError(f"{label} model path is not a file: {path}")
    try:
        model = YOLO(str(path))
    except Exception as exc:
        raise ModelLoadError(f"Failed to load {label} model from {path}: {exc}") from exc
    if model.task != "detect":
        raise ModelLoadError(f"{label} model task is '{model.task}', expected 'detect'.")
    return model


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_annotated(result: ImageDetectionResult) -> Image.Image:
    """Render person and PPE detections on a copy of the original image."""
    with Image.open(result.image_path) as image:
        canvas = image.convert("RGB").copy()

    draw = ImageDraw.Draw(canvas)
    font_size = max(14, min(26, int(round(min(canvas.width, canvas.height) / 38))))
    label_font = _font(font_size)
    header_font = _font(max(14, font_size))
    line_width = max(2, int(round(min(canvas.width, canvas.height) / 240)))

    ordered = sorted(
        result.detections,
        key=lambda det: (0 if det.detector == "person_coco" else 1, det.class_id, -det.confidence),
    )

    for det in ordered:
        color = COLORS.get(det.class_name, (128, 128, 128))
        x1 = max(0, min(canvas.width - 1, det.x1))
        y1 = max(0, min(canvas.height - 1, det.y1))
        x2 = max(0, min(canvas.width - 1, det.x2))
        y2 = max(0, min(canvas.height - 1, det.y2))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        label = f"{det.class_name} {det.confidence:.2f}"
        text_w = draw.textlength(label, font=label_font)
        text_h = font_size + 4
        ty = y1 - text_h - 2
        if ty < 0:
            ty = y1 + 2
        draw.rectangle([x1, ty, x1 + text_w + 6, ty + text_h], fill=color)
        draw.text((x1 + 3, ty + 1), label, fill=(255, 255, 255), font=label_font)

    counts = result.counts()
    header_h = max(34, font_size + 14)
    out = Image.new("RGB", (canvas.width, canvas.height + header_h), (250, 250, 250))
    out.paste(canvas, (0, header_h))
    hdraw = ImageDraw.Draw(out)

    legend = [
        ("person", counts["person"]),
        ("helmet", counts["helmet"]),
        ("head", counts["head"]),
        ("vest", counts["vest"]),
    ]
    x = 8
    for name, count in legend:
        color = COLORS[name]
        hdraw.rectangle([x, 8, x + 14, 22], fill=color)
        text = f"{name} {count}"
        hdraw.text((x + 20, 6), text, fill=(25, 25, 25), font=header_font)
        x += 20 + int(hdraw.textlength(text, font=header_font)) + 20
    hdraw.text(
        (max(x, 8), 6),
        f"| {result.image_path.name}",
        fill=(90, 90, 90),
        font=header_font,
    )
    return out


def _add_header(image: Image.Image, title: str, header_h: int = 34) -> Image.Image:
    out = Image.new("RGB", (image.width, image.height + header_h), (250, 250, 250))
    out.paste(image.convert("RGB"), (0, header_h))
    draw = ImageDraw.Draw(out)
    draw.text((8, 6), title, fill=(25, 25, 25), font=_font(16))
    return out


def make_side_by_side(
    original_path: Path,
    annotated: Image.Image,
    output_path: Path,
    header_h: int = 34,
) -> None:
    with Image.open(original_path) as image:
        original = image.convert("RGB").copy()
    original = _add_header(original, "Original image", header_h)
    gap = 12
    height = max(original.height, annotated.height)
    out = Image.new("RGB", (original.width + annotated.width + gap, height), (238, 238, 238))
    out.paste(original, (0, 0))
    out.paste(annotated, (original.width + gap, 0))
    out.save(output_path, quality=94)


class CombinedDetector:
    """Run a COCO person detector and the custom PPE detector independently."""

    def __init__(self, config: DetectionConfig | None = None):
        self.config = config or DetectionConfig()
        self.device = resolve_device(self.config.device)
        self.person_model = _load_detector(self.config.person_model, "person")
        self.ppe_model = _load_detector(self.config.ppe_model, "PPE")
        self._validate_class_maps()

    def _validate_class_maps(self) -> None:
        person_names = {int(k): str(v) for k, v in self.person_model.names.items()}
        if COCO_PERSON_CLASS_ID not in person_names or person_names[COCO_PERSON_CLASS_ID].lower() != "person":
            raise ModelLoadError(
                "The person model must expose COCO class 0 as 'person'. "
                f"Found mapping: {person_names}"
            )

        ppe_names = {int(k): str(v).lower() for k, v in self.ppe_model.names.items()}
        expected = {k: v.lower() for k, v in PPE_CLASS_NAMES.items()}
        if ppe_names != expected:
            raise ModelLoadError(
                f"PPE model class mapping mismatch. Expected {expected}, found {ppe_names}."
            )

    def detect_image(self, image_path: Path | str) -> ImageDetectionResult:
        results, errors = self.detect_images([image_path])
        if errors:
            raise DetectionError(errors[0][1])
        return results[0]

    def detect_images(self, image_paths: Sequence[Path | str]) -> tuple[list[ImageDetectionResult], list[tuple[str, str]]]:
        """Run both detectors on each valid image.

        Returns (results, errors), where errors is a list of (path, message)
        for files that could not be read or validated.
        """
        valid: list[tuple[Path, int, int]] = []
        errors: list[tuple[str, str]] = []
        seen: set[Path] = set()

        for raw_path in image_paths:
            path = Path(raw_path)
            try:
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                width, height = validate_image(path)
                valid.append((path, width, height))
            except Exception as exc:
                errors.append((str(raw_path), str(exc)))

        if not valid:
            return [], errors

        sources = [str(path) for path, _, _ in valid]
        person_results = self.person_model.predict(
            source=sources,
            classes=[COCO_PERSON_CLASS_ID],
            conf=self.config.person_conf,
            iou=self.config.person_iou,
            imgsz=self.config.person_imgsz,
            device=self.device,
            batch=self.config.batch_size,
            verbose=False,
        )
        ppe_results = self.ppe_model.predict(
            source=sources,
            classes=list(PPE_CLASS_NAMES),
            conf=self.config.ppe_conf,
            iou=self.config.ppe_iou,
            imgsz=self.config.ppe_imgsz,
            device=self.device,
            batch=self.config.batch_size,
            verbose=False,
        )
        if len(person_results) != len(valid) or len(ppe_results) != len(valid):
            raise DetectionError(
                "Detector returned an unexpected number of results: "
                f"images={len(valid)}, person={len(person_results)}, ppe={len(ppe_results)}"
            )

        results: list[ImageDetectionResult] = []
        for (path, width, height), person_result, ppe_result in zip(valid, person_results, ppe_results):
            detections: list[Detection] = []
            detections.extend(self._extract(person_result, "person_coco", {0: "person"}))
            detections.extend(
                self._extract(ppe_result, "ppe_custom", {k: v for k, v in PPE_CLASS_NAMES.items()})
            )
            results.append(
                ImageDetectionResult(
                    image_path=path,
                    width=width,
                    height=height,
                    detections=detections,
                )
            )
        return results, errors

    def detect_frame(
        self,
        frame,
        image_path: Path | str = "<video-frame>",
    ) -> ImageDetectionResult:
        """Run both detectors on one already decoded BGR frame."""
        return self._detect_frame_internal(
            frame,
            image_path=image_path,
            track_people=False,
        )

    def detect_tracked_frame(
        self,
        frame,
        image_path: Path | str = "<video-frame>",
        tracker: str = "bytetrack.yaml",
        persist: bool = True,
    ) -> ImageDetectionResult:
        """Run person tracking and PPE detection on one BGR frame.

        Person boxes receive ByteTrack IDs when the tracker can assign them.
        PPE detections are intentionally untracked.
        """
        return self._detect_frame_internal(
            frame,
            image_path=image_path,
            track_people=True,
            tracker=tracker,
            persist=persist,
        )

    def reset_tracker(self) -> None:
        """Reset the person tracker so IDs do not leak between videos."""
        predictor = getattr(self.person_model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

    def _detect_frame_internal(
        self,
        frame,
        image_path: Path | str,
        track_people: bool,
        tracker: str = "bytetrack.yaml",
        persist: bool = True,
    ) -> ImageDetectionResult:
        height, width = frame.shape[:2]
        if track_people:
            person_results = self.person_model.track(
                source=frame,
                persist=persist,
                tracker=tracker,
                classes=[COCO_PERSON_CLASS_ID],
                conf=self.config.person_conf,
                iou=self.config.person_iou,
                imgsz=self.config.person_imgsz,
                device=self.device,
                verbose=False,
            )
        else:
            person_results = self.person_model.predict(
                source=frame,
                classes=[COCO_PERSON_CLASS_ID],
                conf=self.config.person_conf,
                iou=self.config.person_iou,
                imgsz=self.config.person_imgsz,
                device=self.device,
                verbose=False,
            )
        ppe_results = self.ppe_model.predict(
            source=frame,
            classes=list(PPE_CLASS_NAMES),
            conf=self.config.ppe_conf,
            iou=self.config.ppe_iou,
            imgsz=self.config.ppe_imgsz,
            device=self.device,
            verbose=False,
        )
        if not person_results or not ppe_results:
            raise DetectionError("Detector returned no result for the video frame.")
        if len(person_results) != 1 or len(ppe_results) != 1:
            raise DetectionError(
                "Single-frame inference returned an unexpected number of results: "
                f"person={len(person_results)}, ppe={len(ppe_results)}"
            )

        detections: list[Detection] = []
        detections.extend(
            self._extract(
                person_results[0],
                "person_coco",
                {0: "person"},
                with_track_id=track_people,
            )
        )
        detections.extend(
            self._extract(
                ppe_results[0],
                "ppe_custom",
                {k: v for k, v in PPE_CLASS_NAMES.items()},
            )
        )
        return ImageDetectionResult(
            image_path=Path(image_path),
            width=int(width),
            height=int(height),
            detections=detections,
        )

    @staticmethod
    def _extract(
        result,
        detector: str,
        class_names: dict[int, str],
        with_track_id: bool = False,
    ) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        confidences = boxes.conf.detach().cpu().numpy()
        track_ids: list[int] | None = None
        if with_track_id:
            id_tensor = getattr(boxes, "id", None)
            if id_tensor is not None:
                ids = id_tensor.detach().cpu().numpy().astype(int).tolist()
                if len(ids) != len(confidences):
                    raise DetectionError(
                        "Tracker returned a different number of IDs than person boxes: "
                        f"ids={len(ids)}, boxes={len(confidences)}"
                    )
                track_ids = [int(value) for value in ids]
        detections = []
        for index, (coords, class_id, confidence) in enumerate(
            zip(xyxy, classes, confidences)
        ):
            class_id = int(class_id)
            if class_id not in class_names:
                continue
            detections.append(
                Detection(
                    detector=detector,
                    class_id=class_id,
                    class_name=class_names[class_id],
                    confidence=float(confidence),
                    x1=float(coords[0]),
                    y1=float(coords[1]),
                    x2=float(coords[2]),
                    y2=float(coords[3]),
                    track_id=track_ids[index] if track_ids is not None else None,
                )
            )
        return detections


def _unique_stems(paths: Iterable[Path]) -> dict[Path, str]:
    used: dict[str, int] = {}
    mapping: dict[Path, str] = {}
    for path in paths:
        stem = path.stem
        count = used.get(stem, 0) + 1
        used[stem] = count
        mapping[path] = stem if count == 1 else f"{stem}_{count}"
    return mapping


def write_outputs(
    results: Sequence[ImageDetectionResult],
    errors: Sequence[tuple[str, str]],
    config: DetectionConfig,
    device: str,
    output_dir: Path,
    save_original: bool = True,
    save_side_by_side: bool = True,
) -> dict:
    """Write annotated images, originals, side-by-sides, CSV and JSON outputs."""
    output_dir = Path(output_dir)
    annotated_dir = output_dir / "annotated"
    originals_dir = output_dir / "originals"
    side_by_side_dir = output_dir / "side_by_side"
    for directory in (output_dir, annotated_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if save_original:
        originals_dir.mkdir(parents=True, exist_ok=True)
    if save_side_by_side:
        side_by_side_dir.mkdir(parents=True, exist_ok=True)

    stems = _unique_stems(result.image_path for result in results)

    detection_rows: list[dict] = []
    summary_rows: list[dict] = []
    image_payloads: list[dict] = []

    for result in results:
        stem = stems[result.image_path]
        annotated = render_annotated(result)
        annotated_path = annotated_dir / f"{stem}_annotated.jpg"
        annotated.save(annotated_path, quality=94)

        original_path = ""
        if save_original:
            original_path = str(originals_dir / f"{stem}{result.image_path.suffix.lower()}")
            shutil.copy2(result.image_path, original_path)

        side_path = ""
        if save_side_by_side:
            side_path = str(side_by_side_dir / f"{stem}_side_by_side.jpg")
            make_side_by_side(result.image_path, annotated, Path(side_path))

        counts = result.counts()
        summary_rows.append(
            {
                "image": str(result.image_path),
                "width": result.width,
                "height": result.height,
                "person": counts["person"],
                "helmet": counts["helmet"],
                "head": counts["head"],
                "vest": counts["vest"],
                "total_detections": len(result.detections),
                "annotated": str(annotated_path),
                "original": original_path,
                "side_by_side": side_path,
            }
        )
        image_payloads.append(result.to_dict())

        for det in result.detections:
            row = {
                "image": str(result.image_path),
                **det.to_dict(),
            }
            detection_rows.append(row)

    detection_fields = [
        "image", "detector", "class_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2", "width", "height", "area",
    ]
    with open(output_dir / "detections.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=detection_fields)
        writer.writeheader()
        writer.writerows(detection_rows)

    summary_fields = [
        "image", "width", "height", "person", "helmet", "head", "vest",
        "total_detections", "annotated", "original", "side_by_side",
    ]
    with open(output_dir / "image_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    totals = {
        "images": len(results),
        "person": sum(row["person"] for row in summary_rows),
        "helmet": sum(row["helmet"] for row in summary_rows),
        "head": sum(row["head"] for row in summary_rows),
        "vest": sum(row["vest"] for row in summary_rows),
        "total_detections": sum(row["total_detections"] for row in summary_rows),
    }
    metadata = {
        "phase": "3 - person and PPE detection",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "config": {
            "person_model": str(config.person_model),
            "ppe_model": str(config.ppe_model),
            "person_conf": config.person_conf,
            "ppe_conf": config.ppe_conf,
            "person_iou": config.person_iou,
            "ppe_iou": config.ppe_iou,
            "imgsz": config.imgsz,
            "person_imgsz": config.person_imgsz,
            "ppe_imgsz": config.ppe_imgsz,
            "batch_size": config.batch_size,
        },
        "models": {
            "person": {
                "path": str(config.person_model),
                "task": "detect",
                "classes_used": {"0": "person"},
                "source": "pretrained COCO YOLO",
            },
            "ppe": {
                "path": str(config.ppe_model),
                "task": "detect",
                "classes_used": {str(k): v for k, v in PPE_CLASS_NAMES.items()},
                "source": "custom SiteSentinel checkpoint",
            },
        },
        "totals": totals,
        "errors": [{"path": path, "error": message} for path, message in errors],
    }
    payload = {
        "metadata": metadata,
        "images": image_payloads,
    }
    with open(output_dir / "detections.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata

