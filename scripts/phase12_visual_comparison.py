"""Create Phase 12 audit-frame visual comparisons."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase12_audit import AUDIT_CASES, read_frame
from scripts.phase12_person_recovery import (
    EXPERIMENTS,
    Phase12Detector,
)

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "phase12_person_recovery" / "VISUAL_COMPARISONS"
COMPARISONS = (
    "baseline",
    "person960",
    "tile640_guard",
    "hybrid640_tile640",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--experiments",
        default=",".join(COMPARISONS),
    )
    return parser.parse_args()


def draw_persons(frame, persons, caption: str, recovered: int, duplicates: int):
    canvas = frame.copy()
    for detection in persons:
        confidence = float(detection.confidence)
        if detection.recovery_candidate:
            color = (255, 140, 40)
            thickness = 2
        elif confidence >= 0.35:
            color = (60, 190, 60)
            thickness = 1
        elif confidence >= 0.20:
            color = (40, 170, 240)
            thickness = 1
        else:
            color = (180, 180, 180)
            thickness = 1
        x1, y1, x2, y2 = [
            int(round(value))
            for value in [detection.x1, detection.y1, detection.x2, detection.y2]
        ]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{confidence:.2f}"
        if detection.recovery_candidate:
            label = f"R {label}"
        cv2.putText(
            canvas,
            label,
            (max(0, x1), max(11, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            color,
            1,
            cv2.LINE_AA,
        )
    bar = 46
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
        0.45,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"persons {len(persons)} | recovery {recovered} | dup suppressed {duplicates}",
        (7, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    return output


def fit_height(image, height: int):
    scale = height / float(image.shape[0])
    width = max(1, int(round(image.shape[1] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def make_contact_sheet(images, path: Path):
    height = min(image.shape[0] for image in images)
    resized = [fit_height(image, height) for image in images]
    gap = 10
    width = sum(image.shape[1] for image in resized) + gap * (len(resized) - 1)
    sheet = np.full((height, width, 3), 18, dtype=np.uint8)
    x = 0
    for image in resized:
        sheet[:, x : x + image.shape[1]] = image
        x += image.shape[1] + gap
    cv2.imwrite(str(path), sheet)


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    names = [name.strip() for name in args.experiments.split(",") if name.strip()]
    for name in names:
        if name not in EXPERIMENTS:
            raise SystemExit(f"Unknown experiment: {name}")

    detectors = {name: Phase12Detector(EXPERIMENTS[name]) for name in names}
    rows = []
    for case in AUDIT_CASES:
        frame = read_frame(Path(case["video"]), int(case["frame"]))
        if frame is None:
            print(f"SKIP {case['name']}: cannot read frame")
            continue
        panels = []
        for name in names:
            detector = detectors[name]
            detector.reset_stats()
            result = detector.detect_frame(frame)
            persons = [
                detection
                for detection in result.detections
                if detection.detector == "person_coco"
            ]
            recovered = sum(
                1 for detection in persons if detection.recovery_candidate
            )
            caption = f"{case['name']} | {name}"
            image = draw_persons(
                frame,
                persons,
                caption,
                recovered,
                detector.stats["duplicate_candidates_suppressed"],
            )
            image_path = args.output / f"{case['name']}_{name}.jpg"
            cv2.imwrite(str(image_path), image)
            panels.append(image)
            rows.append(
                {
                    "case": case["name"],
                    "experiment": name,
                    "persons": len(persons),
                    "persons_035": sum(
                        1 for detection in persons if detection.confidence >= 0.35
                    ),
                    "recovered": recovered,
                    "duplicates_suppressed": detector.stats[
                        "duplicate_candidates_suppressed"
                    ],
                    "image": str(image_path),
                }
            )
        make_contact_sheet(
            panels,
            args.output / f"{case['name']}_comparison.jpg",
        )
        print(f"{case['name']}: {len(panels)} panels", flush=True)

    with open(
        args.output / "comparison_index.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "experiment",
                "persons",
                "persons_035",
                "recovered",
                "duplicates_suppressed",
                "image",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
