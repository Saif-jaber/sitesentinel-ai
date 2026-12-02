"""Phase 4 - worker-to-PPE spatial association CLI.

Examples (from the project root, using the project venv):

    .venv\\Scripts\\python.exe scripts\\phase4_association.py ^
        --image "datasets/ppe/val/images/example.jpg"

    .venv\\Scripts\\python.exe scripts\\phase4_association.py ^
        --image-dir "datasets/ppe/val/images" ^
        --output-dir "outputs/phase4_association"

The test split is not used by this script. Phase 3 detections are reused and
linked geometrically. This stage does not infer missing PPE or make violation
decisions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.association import (
    AssociationConfig,
    associate_image,
    write_association_outputs,
)
from src.detection import (
    IMAGE_EXTENSIONS,
    CombinedDetector,
    DetectionConfig,
    DetectionError,
    ModelLoadError,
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
        description="SiteSentinel AI Phase 4: worker-to-PPE spatial association"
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
        default=PROJECT_ROOT
        / "runs"
        / "site_sentinel"
        / "yolov8n_ppe"
        / "weights"
        / "best.pt",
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

    parser.add_argument("--person-margin-x", type=float, default=0.08, help="Expanded person x margin.")
    parser.add_argument("--person-margin-y", type=float, default=0.12, help="Expanded person y margin.")
    parser.add_argument("--min-containment", type=float, default=0.20, help="Minimum expanded containment.")
    parser.add_argument("--head-max-y", type=float, default=0.50, help="Maximum head/helmet relative y.")
    parser.add_argument("--head-max-x-offset", type=float, default=0.48, help="Maximum head/helmet relative x offset.")
    parser.add_argument("--vest-min-y", type=float, default=0.15, help="Minimum vest relative y.")
    parser.add_argument("--vest-max-y", type=float, default=0.90, help="Maximum vest relative y.")
    parser.add_argument("--vest-max-x-offset", type=float, default=0.48, help="Maximum vest relative x offset.")
    parser.add_argument("--accept-score", type=float, default=0.58, help="Accepted association score.")
    parser.add_argument("--uncertain-score", type=float, default=0.42, help="Uncertain association score.")
    parser.add_argument("--ambiguity-margin", type=float, default=0.07, help="Top-two ambiguity margin.")
    parser.add_argument("--person-duplicate-iou", type=float, default=0.70, help="Person duplicate IoU.")
    parser.add_argument(
        "--person-duplicate-containment",
        type=float,
        default=0.90,
        help="Person duplicate smaller-box containment.",
    )
    parser.add_argument(
        "--same-class-duplicate-iou",
        type=float,
        default=0.80,
        help="Same-class PPE duplicate IoU threshold.",
    )
    parser.add_argument(
        "--cross-class-duplicate-iou",
        type=float,
        default=0.80,
        help="Helmet/head duplicate IoU threshold.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase4_association",
        help="Output directory.",
    )
    parser.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Do not create original-vs-association side-by-side images.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    images = collect_images(args.image_args + args.images, args.image_dir)
    if not images:
        print("ERROR: No input images supplied. Pass image paths or --image-dir.", file=sys.stderr)
        return 2

    detection_config = DetectionConfig(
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
    try:
        association_config = AssociationConfig(
            person_margin_x=args.person_margin_x,
            person_margin_y=args.person_margin_y,
            min_containment=args.min_containment,
            head_max_y=args.head_max_y,
            head_max_x_offset=args.head_max_x_offset,
            vest_min_y=args.vest_min_y,
            vest_max_y=args.vest_max_y,
            vest_max_x_offset=args.vest_max_x_offset,
            accept_score=args.accept_score,
            uncertain_score=args.uncertain_score,
            ambiguity_margin=args.ambiguity_margin,
            person_duplicate_iou=args.person_duplicate_iou,
            person_duplicate_containment=args.person_duplicate_containment,
            same_class_duplicate_iou=args.same_class_duplicate_iou,
            cross_class_duplicate_iou=args.cross_class_duplicate_iou,
        )
    except ValueError as exc:
        print(f"ERROR: invalid association configuration: {exc}", file=sys.stderr)
        return 2

    print("=" * 72)
    print("SITESENTINEL AI - PHASE 4 WORKER-TO-PPE ASSOCIATION")
    print("=" * 72)
    print(
        f"Person model: {detection_config.person_model} "
        f"(conf={detection_config.person_conf}, iou={detection_config.person_iou})"
    )
    print(
        f"PPE model:    {detection_config.ppe_model} "
        f"(conf={detection_config.ppe_conf}, iou={detection_config.ppe_iou})"
    )
    print(f"Images:       {len(images)}")
    print(f"Output:       {args.output_dir}")
    print(
        "Association: "
        f"accept={association_config.accept_score}, "
        f"uncertain={association_config.uncertain_score}, "
        f"margin={association_config.ambiguity_margin}"
    )

    try:
        detector = CombinedDetector(detection_config)
    except ModelLoadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR while initializing detectors: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Device:       {detector.device}")

    try:
        detection_results, errors = detector.detect_images(images)
    except DetectionError as exc:
        print(f"ERROR during detection: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR during detection: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    for path, message in errors:
        print(f"SKIPPED: {path}: {message}", file=sys.stderr)
    if not detection_results:
        print("ERROR: No images could be processed.", file=sys.stderr)
        return 1

    try:
        association_results = [
            associate_image(result, association_config) for result in detection_results
        ]
    except Exception as exc:
        print(f"ERROR during association: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        metadata = write_association_outputs(
            results=association_results,
            errors=errors,
            detection_config=detection_config,
            association_config=association_config,
            device=detector.device,
            output_dir=args.output_dir,
            save_side_by_side=not args.no_side_by_side,
        )
    except Exception as exc:
        print(f"ERROR while writing outputs: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    totals = metadata["totals"]
    print("-" * 72)
    print(
        f"Processed {totals['images']} image(s): "
        f"persons={totals['person_detections']}, "
        f"duplicate_persons={totals['duplicate_persons_excluded']}, "
        f"worker_candidates={totals['workers']}, ppe={totals['ppe_detections']}"
    )
    for class_name in ("helmet", "head", "vest"):
        class_stats = totals[class_name]
        print(
            f"{class_name:>6}: detections={class_stats['detections']}, "
            f"assigned={class_stats['assigned_detections']}, "
            f"unassigned={class_stats['unassigned_detections']}, "
            f"associated_links={class_stats['associated_links']}, "
            f"uncertain_links={class_stats['uncertain_links']}, "
            f"workers_without_link={class_stats['workers_without_link']}"
        )
    print(
        f"Workers: any_link={totals['workers_with_any_link']}, "
        f"fully_associated={totals['workers_fully_associated']}, "
        f"uncertain={totals['workers_with_uncertainty']}, "
        f"not_associated={totals['workers_not_associated']}"
    )
    print(
        f"Ambiguous detections: {totals['ambiguous_detections']} | "
        f"conflict detections: {totals['conflict_detections']}"
    )
    if errors:
        print(f"Skipped {len(errors)} invalid image(s).")
    print(f"Annotated images: {args.output_dir / 'annotated'}")
    print(f"Side-by-sides:    {args.output_dir / 'side_by_side'}")
    print(f"Associations CSV: {args.output_dir / 'associations.csv'}")
    print(f"Associations JSON:{args.output_dir / 'associations.json'}")
    print(f"Run metadata:     {args.output_dir / 'run_metadata.json'}")
    print("NOTE: association status is geometric; it is not a missing-PPE violation decision.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
