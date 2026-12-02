"""Build reproducible Phase 11 evidence for the frame-332 partial-worker failure."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase9_robustness import extract_boxes, greedy_nms, tile_windows
from src.detection.pipeline import (
    COCO_PERSON_CLASS_ID,
    DEFAULT_PERSON_MODEL,
    DEFAULT_PPE_MODEL,
    PPE_CLASS_NAMES,
    _load_detector,
    resolve_device,
)
from src.experimental.partial_recovery import (
    PartialRecoveryConfig,
    recover_partial_workers,
)

DEFAULT_VIDEO = (
    PROJECT_ROOT
    / "outputs"
    / "dashboard"
    / "uploads"
    / "571c68804763"
    / "videoplayback.mp4"
)
DEFAULT_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "dashboard"
    / "runs"
    / "20261110T084719Z-3cc81b"
    / "videoplayback"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "phase11_generalization" / "frames"

PERSON_COLORS = {
    "person": (60, 200, 60),
    "partial": (230, 80, 230),
}
PPE_COLORS = {
    "helmet": (40, 40, 230),
    "head": (30, 150, 240),
    "vest": (240, 130, 40),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--frame", type=int, default=332)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def read_frame(video: Path, frame_index: int):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Cannot read frame {frame_index} from {video}")
        return frame
    finally:
        capture.release()


def predict(
    model,
    image,
    classes: list[int],
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    detector: str,
    class_names: dict[int, str],
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    canvas_width: int | None = None,
    canvas_height: int | None = None,
):
    results = model.predict(
        source=image,
        classes=classes,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    if not results:
        return []
    height, width = image.shape[:2]
    return extract_boxes(
        results[0],
        detector,
        class_names,
        width=canvas_width or width,
        height=canvas_height or height,
        offset_x=offset_x,
        offset_y=offset_y,
    )


def predict_tiled(
    model,
    image,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    grid: int,
    overlap: float,
    nms_iou: float,
):
    height, width = image.shape[:2]
    detections = []
    for x1, y1, x2, y2, _ in tile_windows(width, height, grid=grid, overlap=overlap):
        tile = image[y1:y2, x1:x2]
        if tile.size == 0:
            continue
        detections.extend(
            predict(
                model,
                tile,
                classes=[COCO_PERSON_CLASS_ID],
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                detector="person_coco",
                class_names={COCO_PERSON_CLASS_ID: "person"},
                offset_x=float(x1),
                offset_y=float(y1),
                canvas_width=width,
                canvas_height=height,
            )
        )
    return greedy_nms(detections, nms_iou)


def serialise(detections):
    return [detection.to_dict() for detection in detections]


def draw_detections(image, persons, ppe, recovered):
    canvas = image.copy()
    for detection in persons:
        color = PERSON_COLORS["partial"] if detection.partial_candidate else PERSON_COLORS["person"]
        thickness = 2 if detection.partial_candidate else 1
        cv2.rectangle(
            canvas,
            (int(detection.x1), int(detection.y1)),
            (int(detection.x2), int(detection.y2)),
            color,
            thickness,
        )
        label = (
            f"{'partial' if detection.partial_candidate else 'person'} "
            f"{detection.confidence:.2f}"
        )
        cv2.putText(
            canvas,
            label,
            (int(detection.x1), max(12, int(detection.y1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )
    for detection in ppe:
        color = PPE_COLORS.get(detection.class_name, (200, 200, 200))
        cv2.rectangle(
            canvas,
            (int(detection.x1), int(detection.y1)),
            (int(detection.x2), int(detection.y2)),
            color,
            1,
        )
        cv2.putText(
            canvas,
            f"{detection.class_name} {detection.confidence:.2f}",
            (int(detection.x1), max(12, int(detection.y1) - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            color,
            1,
            cv2.LINE_AA,
        )
    for detection in recovered:
        cv2.rectangle(
            canvas,
            (int(detection.x1), int(detection.y1)),
            (int(detection.x2), int(detection.y2)),
            PERSON_COLORS["partial"],
            2,
        )
        cv2.putText(
            canvas,
            f"recovered {detection.confidence:.2f}",
            (int(detection.x1), max(12, int(detection.y1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            PERSON_COLORS["partial"],
            1,
            cv2.LINE_AA,
        )
    return canvas


def write_crop(image, name: str, box, scale: int, output_dir: Path) -> str:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    enlarged = cv2.resize(
        crop,
        (crop.shape[1] * scale, crop.shape[0] * scale),
        interpolation=cv2.INTER_CUBIC,
    )
    path = output_dir / f"{name}.png"
    cv2.imwrite(str(path), enlarged)
    return str(path)


def read_baseline_rows(run_dir: Path, frame_index: int):
    frames_path = run_dir / "frames.csv"
    detections_path = run_dir / "detections.csv"
    frames = []
    detections = []
    if frames_path.exists():
        with open(frames_path, newline="", encoding="utf-8") as handle:
            frames = [
                row
                for row in csv.DictReader(handle)
                if int(row["frame_index"]) == frame_index
            ]
    if detections_path.exists():
        with open(detections_path, newline="", encoding="utf-8") as handle:
            detections = [
                row
                for row in csv.DictReader(handle)
                if int(row["frame_index"]) == frame_index
            ]
    return frames, detections


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    image = read_frame(args.video, args.frame)
    height, width = image.shape[:2]
    frame_path = args.output / f"{args.video.stem}_frame_{args.frame:03d}.png"
    cv2.imwrite(str(frame_path), image)

    person_model = _load_detector(DEFAULT_PERSON_MODEL, "person")
    ppe_model = _load_detector(DEFAULT_PPE_MODEL, "PPE")

    person_sweeps = {}
    for imgsz in (640, 960, 1280, 1600):
        person_sweeps[str(imgsz)] = predict(
            person_model,
            image,
            classes=[COCO_PERSON_CLASS_ID],
            imgsz=imgsz,
            conf=0.03,
            iou=0.70,
            device=device,
            detector="person_coco",
            class_names={COCO_PERSON_CLASS_ID: "person"},
        )

    tiled = {}
    for grid in (2, 3, 4):
        tiled[f"grid{grid}"] = {
            "conf035": predict_tiled(
                person_model,
                image,
                imgsz=640,
                conf=0.35,
                iou=0.70,
                device=device,
                grid=grid,
                overlap=0.10,
                nms_iou=0.50,
            ),
            "conf015": predict_tiled(
                person_model,
                image,
                imgsz=640,
                conf=0.15,
                iou=0.70,
                device=device,
                grid=grid,
                overlap=0.10,
                nms_iou=0.50,
            ),
        }

    ppe_sweeps = {}
    for imgsz in (640, 960, 1280):
        ppe_sweeps[str(imgsz)] = predict(
            ppe_model,
            image,
            classes=list(PPE_CLASS_NAMES),
            imgsz=imgsz,
            conf=0.03,
            iou=0.70,
            device=device,
            detector="ppe_custom",
            class_names={key: value for key, value in PPE_CLASS_NAMES.items()},
        )

    recovery_config = PartialRecoveryConfig()
    recovered = recover_partial_workers(
        person_sweeps["640"],
        ppe_sweeps["1280"],
        width,
        height,
        recovery_config,
    )

    baseline_frames, baseline_detections = read_baseline_rows(
        args.run, args.frame
    )

    overlays = {}
    for name, persons, ppe, recovered_items in (
        ("person640", person_sweeps["640"], [], []),
        ("person1280", person_sweeps["1280"], [], []),
        ("ppe1280", [], ppe_sweeps["1280"], []),
        (
            "recovery",
            person_sweeps["640"] + recovered,
            ppe_sweeps["1280"],
            recovered,
        ),
    ):
        canvas = draw_detections(image, persons, ppe, recovered_items)
        path = args.output / f"frame{args.frame:03d}_overlay_{name}.png"
        cv2.imwrite(str(path), canvas)
        overlays[name] = str(path)

    crops = {
        "left_workers": write_crop(
            image, f"frame{args.frame:03d}_crop_left_workers", (100, 150, 310, 265), 4, args.output
        ),
        "center_right": write_crop(
            image, f"frame{args.frame:03d}_crop_center_right", (470, 90, 620, 210), 4, args.output
        ),
        "right_edge": write_crop(
            image, f"frame{args.frame:03d}_crop_right_edge", (590, 90, 640, 230), 4, args.output
        ),
        "background": write_crop(
            image, f"frame{args.frame:03d}_crop_background", (360, 50, 460, 130), 4, args.output
        ),
    }

    payload = {
        "video": str(args.video),
        "frame_index": int(args.frame),
        "timestamp_seconds": round(args.frame / 24.937028, 6),
        "width": int(width),
        "height": int(height),
        "device": device,
        "models": {
            "person": str(DEFAULT_PERSON_MODEL),
            "ppe": str(DEFAULT_PPE_MODEL),
        },
        "baseline_run": str(args.run),
        "baseline_workers": baseline_frames,
        "baseline_detections": baseline_detections,
        "person_sweeps": {
            key: serialise(value) for key, value in person_sweeps.items()
        },
        "tiled": {
            key: {
                variant: serialise(value)
                for variant, value in variants.items()
            }
            for key, variants in tiled.items()
        },
        "ppe_sweeps": {
            key: serialise(value) for key, value in ppe_sweeps.items()
        },
        "recovery": {
            "config": {
                "min_helmet_confidence": recovery_config.min_helmet_confidence,
                "min_vest_confidence": recovery_config.min_vest_confidence,
                "candidate_confidence_cap": recovery_config.candidate_confidence_cap,
            },
            "candidates": serialise(recovered),
        },
        "overlays": overlays,
        "crops": crops,
    }
    diagnostics_path = args.output.parent / "frame332_diagnostics.json"
    with open(diagnostics_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps({"diagnostics": str(diagnostics_path), "overlays": overlays, "crops": crops}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
