"""Phase 3 - independent person and PPE detection CLI.

Examples (from the project root, using the project venv):

    .venv\\Scripts\\python.exe scripts\\phase3_detection.py ^
        --image "datasets/ppe/val/images/example.jpg"

    .venv\\Scripts\\python.exe scripts\\phase3_detection.py ^
        --image-dir "datasets/ppe/val/images" ^
        --person-conf 0.35 --ppe-conf 0.25 ^
        --output-dir "outputs/phase3_detection"

The test split is not used by this script. Detectors are independent; no
worker-to-PPE association or missing-equipment inference is performed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection import (
    IMAGE_EXTENSIONS,
    CombinedDetector,
    DetectionConfig,
    DetectionError,
    ModelLoadError,
    write_outputs,
)


def collect_images(image_args: list[Path], image_dirs: list[Path]) -> list[Path]:
    images: list[Path] = []
    for path in image_args:
        images.append(path)
    for directory in image_dirs:
        if not directory.exists():
            print(f"WARNING: image directory not found: {directory}", file=sys.stderr)
            continue
        if not directory.is_dir():
            print(f"WARNING: not a directory: {directory}", file=sys.stderr)
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(path)

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in images:
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SiteSentinel AI Phase 3: independent person + PPE detection"
    )
    parser.add_argument(
        "image_args",
        nargs="*",
        type=Path,
        help="One or more image paths.",
    )
    parser.add_argument(
        "--image",
        dest="images",
        action="append",
        type=Path,
        default=[],
        help="Image path (repeatable).",
    )
    parser.add_argument(
        "--image-dir",
        action="append",
        type=Path,
        default=[],
        help="Directory of images (repeatable, non-recursive).",
    )
    parser.add_argument(
        "--person-model",
        type=Path,
        default=PROJECT_ROOT / "yolov8n.pt",
        help="Pretrained COCO YOLO model used only for person detection.",
    )
    parser.add_argument(
        "--ppe-model",
        type=Path,
        default=PROJECT_ROOT / "runs" / "site_sentinel" / "yolov8n_ppe" / "weights" / "best.pt",
        help="Custom PPE YOLO checkpoint.",
    )
    parser.add_argument("--person-conf", type=float, default=0.35, help="Person confidence threshold.")
    parser.add_argument("--ppe-conf", type=float, default=0.25, help="PPE confidence threshold.")
    parser.add_argument("--person-iou", type=float, default=0.70, help="Person NMS IoU threshold.")
    parser.add_argument("--ppe-iou", type=float, default=0.70, help="PPE NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, cuda, cuda:0, or a GPU index.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase3_detection",
        help="Output directory.",
    )
    parser.add_argument(
        "--no-original",
        action="store_true",
        help="Do not copy original images alongside the annotated results.",
    )
    parser.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Do not create original-vs-annotated side-by-side images.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    images = collect_images(args.image_args + args.images, args.image_dir)
    if not images:
        print("ERROR: No input images supplied. Pass image paths or --image-dir.", file=sys.stderr)
        return 2

    config = DetectionConfig(
        person_model=args.person_model,
        ppe_model=args.ppe_model,
        person_conf=args.person_conf,
        ppe_conf=args.ppe_conf,
        person_iou=args.person_iou,
        ppe_iou=args.ppe_iou,
        imgsz=args.imgsz,
        device=args.device,
        batch_size=args.batch_size,
    )

    print("=" * 72)
    print("SITESENTINEL AI - PHASE 3 PERSON + PPE DETECTION")
    print("=" * 72)
    print(f"Person model: {config.person_model} (conf={config.person_conf}, iou={config.person_iou})")
    print(f"PPE model:    {config.ppe_model} (conf={config.ppe_conf}, iou={config.ppe_iou})")
    print(f"Images:       {len(images)}")
    print(f"Output:       {args.output_dir}")

    try:
        detector = CombinedDetector(config)
    except ModelLoadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR while initializing detectors: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Device:       {detector.device}")
    print(f"Person classes: {detector.person_model.names.get(0)} (COCO class 0)")
    print(f"PPE classes:    {detector.ppe_model.names}")

    try:
        results, errors = detector.detect_images(images)
    except DetectionError as exc:
        print(f"ERROR during detection: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR during detection: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    for path, message in errors:
        print(f"SKIPPED: {path}: {message}", file=sys.stderr)
    if not results:
        print("ERROR: No images could be processed.", file=sys.stderr)
        return 1

    metadata = write_outputs(
        results=results,
        errors=errors,
        config=config,
        device=detector.device,
        output_dir=args.output_dir,
        save_original=not args.no_original,
        save_side_by_side=not args.no_side_by_side,
    )

    totals = metadata["totals"]
    print("-" * 72)
    print(
        f"Processed {totals['images']} image(s): "
        f"person={totals['person']}, helmet={totals['helmet']}, "
        f"head={totals['head']}, vest={totals['vest']} "
        f"({totals['total_detections']} detections total)"
    )
    if errors:
        print(f"Skipped {len(errors)} invalid image(s).")
    print(f"Annotated images: {args.output_dir / 'annotated'}")
    print(f"Structured data:  {args.output_dir / 'detections.csv'}")
    print(f"JSON data:        {args.output_dir / 'detections.json'}")
    print(f"Run metadata:     {args.output_dir / 'run_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
