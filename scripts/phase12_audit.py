"""Reproducible Phase 12 person-detection failure audit."""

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

from scripts.phase8_independent_testing import safe_stem
from scripts.phase9_robustness import (
    DEFAULT_PERSON_MODEL,
    box_iou,
    extract_boxes,
    greedy_nms,
    tile_windows,
)
from src.detection.pipeline import (
    COCO_PERSON_CLASS_ID,
    _load_detector,
    resolve_device,
)

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "phase12_person_recovery" / "audit"
VIDEO_DIR = PROJECT_ROOT / "datasets" / "independent_testing"
DASHBOARD_VIDEO = (
    PROJECT_ROOT
    / "outputs"
    / "dashboard"
    / "uploads"
    / "571c68804763"
    / "videoplayback.mp4"
)
AUDIT_CASES = (
    {
        "name": "dashboard_frame332",
        "video": DASHBOARD_VIDEO,
        "frame": 332,
        "failure_types": [
            "complete_small_workers",
            "partial_occlusion",
            "upper_body_only",
        ],
        "notes": (
            "Baseline sees only the right-edge worker. Center-right workers are "
            "below the 640 confidence threshold; the lower-left worker is "
            "occluded and only has helmet+vest evidence."
        ),
        "rois": {
            "left_partial": [100, 168, 158, 238],
            "standing": [495, 115, 530, 160],
            "bending": [555, 122, 600, 168],
            "right_edge": [618, 118, 640, 188],
        },
    },
    {
        "name": "vid1_frame1103",
        "video": VIDEO_DIR / "vid1.mp4",
        "frame": 1103,
        "failure_types": [
            "small_distant_worker",
            "edge_worker",
            "duplicate_risk",
        ],
        "notes": (
            "Baseline sees the main foreground worker and the left-edge worker. "
            "The small worker near the top edge is only 0.331 at 640 and falls "
            "to 0.038-0.045 at higher person resolution/tile passes. Tiled "
            "inference also adds duplicate boxes around the foreground worker."
        ),
        "rois": {
            "top_distant": [340, 0, 400, 50],
            "left_edge": [0, 240, 80, 360],
            "foreground": [120, 90, 260, 360],
        },
    },
    {
        "name": "vid2_frame197",
        "video": VIDEO_DIR / "vid2.mp4",
        "frame": 197,
        "failure_types": [
            "small_distant_workers",
            "overhead_camera",
            "low_resolution",
        ],
        "notes": (
            "Baseline emits zero person boxes at the production 0.35 threshold "
            "while multiple small rooftop workers are visible; at 0.05 it emits "
            "six low-confidence boxes. Higher resolution and tiled inference "
            "raise several rooftop workers above 0.35."
        ),
        "rois": {
            "rooftop": [250, 45, 450, 125],
        },
    },
    {
        "name": "vid3_frame152",
        "video": VIDEO_DIR / "vid3.mp4",
        "frame": 152,
        "failure_types": [
            "partial_occlusion",
            "upper_body_only",
            "low_resolution",
        ],
        "notes": (
            "A worker sits on a steel beam with the lower body occluded. The "
            "baseline detects the sitting worker at 0.556 but only weakly "
            "captures the lower partial worker; higher resolution and tiled "
            "inference strengthen the lower-body evidence."
        ),
        "rois": {
            "sitting_worker": [0, 150, 180, 900],
            "lower_partial": [40, 650, 220, 1250],
        },
    },
    {
        "name": "vid3_frame426",
        "video": VIDEO_DIR / "vid3.mp4",
        "frame": 426,
        "failure_types": [
            "duplicate_boxes",
            "overlapping_detections",
            "tracking_risk",
        ],
        "notes": (
            "Tiled inference recovers additional workers but produces "
            "overlapping boxes around the crouching worker and nearby people."
        ),
        "rois": {
            "upper_worker": [250, 0, 720, 600],
            "lower_worker": [250, 450, 720, 1280],
        },
    },
    {
        "name": "vid4_frame453",
        "video": VIDEO_DIR / "vid 4.mp4",
        "frame": 453,
        "failure_types": [
            "low_light",
            "occlusion",
            "false_person_detection",
            "tracking_risk",
        ],
        "notes": (
            "Night scene with multiple workers. Baseline also emits a large "
            "false person box on the foreground shadow; higher PPE resolution "
            "adds head evidence to that shadow."
        ),
        "rois": {
            "workers_top": [0, 0, 480, 300],
            "shadow": [0, 300, 480, 854],
        },
    },
)
THRESHOLDS = (0.05, 0.10, 0.20, 0.25, 0.35, 0.50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--conf-floor", type=float, default=0.03)
    parser.add_argument("--iou", type=float, default=0.70)
    return parser.parse_args()


def read_frame(video: Path, frame_index: int):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    capture.release()
    return frame if ok else None


def predict_person(
    model,
    frame,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
):
    results = model.predict(
        source=frame,
        classes=[COCO_PERSON_CLASS_ID],
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        max_det=300,
        verbose=False,
    )
    if not results:
        return []
    height, width = frame.shape[:2]
    return extract_boxes(
        results[0],
        "person_coco",
        {COCO_PERSON_CLASS_ID: "person"},
        width=width,
        height=height,
    )


def predict_tiled(
    model,
    frame,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    grid: int = 2,
    overlap: float = 0.10,
    nms_iou: float = 0.50,
):
    height, width = frame.shape[:2]
    raw = []
    for x1, y1, x2, y2, _source in tile_windows(
        width, height, grid=grid, overlap=overlap
    ):
        tile = frame[y1:y2, x1:x2]
        if tile.size == 0:
            continue
        results = model.predict(
            source=tile,
            classes=[COCO_PERSON_CLASS_ID],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            max_det=300,
            verbose=False,
        )
        if not results:
            continue
        raw.extend(
            extract_boxes(
                results[0],
                "person_coco",
                {COCO_PERSON_CLASS_ID: "person"},
                width=width,
                height=height,
                offset_x=float(x1),
                offset_y=float(y1),
            )
        )
    merged = greedy_nms(raw, iou_threshold=nms_iou)
    return raw, merged


def duplicate_stats(detections) -> dict:
    pairs = []
    for index, first in enumerate(detections):
        for second in detections[index + 1 :]:
            iou = box_iou(
                [first.x1, first.y1, first.x2, first.y2],
                [second.x1, second.y1, second.x2, second.y2],
            )
            intersection = max(
                0.0,
                min(first.x2, second.x2) - max(first.x1, second.x1),
            ) * max(
                0.0,
                min(first.y2, second.y2) - max(first.y1, second.y1),
            )
            smaller_area = min(first.area, second.area)
            containment = intersection / smaller_area if smaller_area > 0 else 0.0
            if iou >= 0.30 or containment >= 0.80:
                pairs.append(
                    {
                        "first": [round(value, 2) for value in [first.x1, first.y1, first.x2, first.y2]],
                        "second": [round(value, 2) for value in [second.x1, second.y1, second.x2, second.y2]],
                        "iou": round(float(iou), 4),
                        "containment": round(float(containment), 4),
                    }
                )
    return {
        "pairs": pairs,
        "iou_ge_030": sum(1 for item in pairs if item["iou"] >= 0.30),
        "iou_ge_050": sum(1 for item in pairs if item["iou"] >= 0.50),
        "iou_ge_070": sum(1 for item in pairs if item["iou"] >= 0.70),
        "containment_ge_080": sum(
            1 for item in pairs if item["containment"] >= 0.80
        ),
    }


def threshold_counts(detections) -> dict:
    return {
        str(threshold): sum(
            1 for detection in detections if detection.confidence >= threshold
        )
        for threshold in THRESHOLDS
    }


def roi_hits(detections, rois: dict) -> dict:
    hits = {}
    for name, roi in rois.items():
        x1, y1, x2, y2 = roi
        matched = []
        for detection in detections:
            center_x = (detection.x1 + detection.x2) / 2.0
            center_y = (detection.y1 + detection.y2) / 2.0
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                matched.append(
                    {
                        "confidence": round(float(detection.confidence), 6),
                        "bbox": [
                            round(float(detection.x1), 2),
                            round(float(detection.y1), 2),
                            round(float(detection.x2), 2),
                            round(float(detection.y2), 2),
                        ],
                    }
                )
        matched.sort(key=lambda item: -item["confidence"])
        hits[name] = matched
    return hits


def draw_overlay(frame, detections, caption: str):
    canvas = frame.copy()
    for detection in detections:
        confidence = float(detection.confidence)
        if confidence >= 0.35:
            color = (60, 190, 60)
        elif confidence >= 0.20:
            color = (40, 170, 240)
        else:
            color = (180, 180, 180)
        x1, y1, x2, y2 = [
            int(round(value))
            for value in [detection.x1, detection.y1, detection.x2, detection.y2]
        ]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            canvas,
            f"{confidence:.2f}",
            (max(0, x1), max(11, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            color,
            1,
            cv2.LINE_AA,
        )
    bar = 26
    output = cv2.copyMakeBorder(
        canvas,
        bar,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    cv2.putText(
        output,
        caption,
        (7, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return output


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output / "frames"
    crops_dir = args.output / "crops"
    frames_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    model = _load_detector(DEFAULT_PERSON_MODEL, "person")
    results = []
    index_rows = []

    for case in AUDIT_CASES:
        video = Path(case["video"])
        frame = read_frame(video, int(case["frame"]))
        if frame is None:
            print(f"SKIP {case['name']}: cannot read frame")
            continue
        height, width = frame.shape[:2]
        stem = safe_stem(video)
        case_result = {
            "name": case["name"],
            "video": str(video),
            "video_name": video.name,
            "frame_index": int(case["frame"]),
            "width": int(width),
            "height": int(height),
            "failure_types": list(case["failure_types"]),
            "notes": case["notes"],
            "rois": case["rois"],
            "sweeps": {},
        }
        sweep_images = {}
        for imgsz in (640, 960, 1280):
            detections = predict_person(
                model,
                frame,
                imgsz=imgsz,
                conf=args.conf_floor,
                iou=args.iou,
                device=device,
            )
            name = f"person{imgsz}"
            image = draw_overlay(
                frame,
                detections,
                f"{case['name']} | {name} | persons>=0.05 "
                f"{sum(1 for d in detections if d.confidence >= 0.05)}",
            )
            image_path = frames_dir / f"{case['name']}_{name}.jpg"
            cv2.imwrite(str(image_path), image)
            sweep_images[name] = image
            case_result["sweeps"][name] = {
                "imgsz": imgsz,
                "detections": [
                    detection.to_dict()
                    for detection in sorted(
                        detections, key=lambda item: -item.confidence
                    )
                    if detection.confidence >= args.conf_floor
                ],
                "threshold_counts": threshold_counts(detections),
                "roi_hits": roi_hits(detections, case["rois"]),
                "duplicate_stats": duplicate_stats(detections),
                "image": str(image_path),
            }
            index_rows.append(
                {
                    "case": case["name"],
                    "video": video.name,
                    "frame_index": int(case["frame"]),
                    "sweep": name,
                    "persons_005": case_result["sweeps"][name]["threshold_counts"]["0.05"],
                    "persons_035": case_result["sweeps"][name]["threshold_counts"]["0.35"],
                    "image": str(image_path),
                }
            )

        raw, merged = predict_tiled(
            model,
            frame,
            imgsz=640,
            conf=args.conf_floor,
            iou=args.iou,
            device=device,
        )
        name = "tile640"
        image = draw_overlay(
            frame,
            merged,
            f"{case['name']} | {name} | raw {len(raw)} -> merged {len(merged)}",
        )
        image_path = frames_dir / f"{case['name']}_{name}.jpg"
        cv2.imwrite(str(image_path), image)
        sweep_images[name] = image
        case_result["sweeps"][name] = {
            "imgsz": 640,
            "raw_detections": len(raw),
            "detections": [
                detection.to_dict()
                for detection in sorted(
                    merged, key=lambda item: -item.confidence
                )
            ],
            "threshold_counts": threshold_counts(merged),
            "roi_hits": roi_hits(merged, case["rois"]),
            "duplicate_stats": duplicate_stats(merged),
            "raw_duplicate_stats": duplicate_stats(raw),
            "image": str(image_path),
        }
        index_rows.append(
            {
                "case": case["name"],
                "video": video.name,
                "frame_index": int(case["frame"]),
                "sweep": name,
                "persons_005": case_result["sweeps"][name]["threshold_counts"]["0.05"],
                "persons_035": case_result["sweeps"][name]["threshold_counts"]["0.35"],
                "image": str(image_path),
            }
        )

        for roi_name, roi in case["rois"].items():
            x1, y1, x2, y2 = [int(value) for value in roi]
            pad = 18
            left = max(0, x1 - pad)
            top = max(0, y1 - pad)
            right = min(width, x2 + pad)
            bottom = min(height, y2 + pad)
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            cv2.imwrite(
                str(crops_dir / f"{case['name']}_{roi_name}.jpg"),
                crop,
            )
        results.append(case_result)
        print(
            f"{case['name']}: 640={case_result['sweeps']['person640']['threshold_counts']['0.05']} "
            f"960={case_result['sweeps']['person960']['threshold_counts']['0.05']} "
            f"1280={case_result['sweeps']['person1280']['threshold_counts']['0.05']} "
            f"tile640={case_result['sweeps']['tile640']['threshold_counts']['0.05']}",
            flush=True,
        )

    with open(args.output / "audit_results.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "device": device,
                "person_model": str(DEFAULT_PERSON_MODEL),
                "conf_floor": args.conf_floor,
                "iou": args.iou,
                "cases": results,
            },
            handle,
            indent=2,
        )
    with open(args.output / "audit_index.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "video",
                "frame_index",
                "sweep",
                "persons_005",
                "persons_035",
                "image",
            ],
        )
        writer.writeheader()
        writer.writerows(index_rows)
    print(json.dumps({"output": str(args.output), "cases": len(results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
