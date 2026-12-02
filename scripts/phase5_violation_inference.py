"""Phase 5 - worker-level safety violation inference CLI.

The script consumes the Phase 4 associations.json output. It does not rerun
either YOLO model, retrain anything, or require the test split.

Examples (from the project root, using the project venv):

    .venv\\Scripts\\python.exe scripts\\phase5_violation_inference.py

    .venv\\Scripts\\python.exe scripts\\phase5_violation_inference.py ^
        --associations-json "outputs/phase4_association/associations.json" ^
        --output-dir "outputs/phase5_violation_inference"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.association import load_association_results
from src.violation import (
    OVERALL_STATUSES,
    ViolationConfig,
    assess_image,
    write_violation_outputs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SiteSentinel AI Phase 5: worker-level safety violation inference"
    )
    parser.add_argument(
        "--associations-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase4_association" / "associations.json",
        help="Phase 4 associations.json input.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase5_violation_inference",
        help="Output directory.",
    )
    parser.add_argument(
        "--min-person-confidence",
        type=float,
        default=0.35,
        help="Minimum person confidence for a reliable worker candidate.",
    )
    parser.add_argument(
        "--min-association-score",
        type=float,
        default=0.58,
        help="Minimum Phase 4 association score for positive evidence.",
    )
    parser.add_argument(
        "--min-ppe-evidence-confidence",
        type=float,
        default=0.25,
        help="Minimum PPE detection confidence for positive evidence.",
    )
    parser.add_argument(
        "--min-person-height-ratio",
        type=float,
        default=0.08,
        help="Minimum visible person height as a fraction of image height.",
    )
    parser.add_argument(
        "--min-person-visible-ratio",
        type=float,
        default=0.70,
        help="Minimum fraction of the person box inside the image.",
    )
    parser.add_argument(
        "--max-person-aspect-ratio",
        type=float,
        default=1.20,
        help="Maximum width/height before a person box is treated as merged/wide.",
    )
    parser.add_argument(
        "--torso-top-ratio",
        type=float,
        default=0.20,
        help="Torso top as a fraction of person-box height.",
    )
    parser.add_argument(
        "--torso-bottom-ratio",
        type=float,
        default=0.80,
        help="Torso bottom as a fraction of person-box height.",
    )
    parser.add_argument(
        "--min-torso-visible-ratio",
        type=float,
        default=0.60,
        help="Minimum fraction of the torso region inside the image.",
    )
    parser.add_argument(
        "--max-torso-person-overlap",
        type=float,
        default=0.35,
        help="Maximum torso overlap with another worker box before it is occluded.",
    )
    parser.add_argument(
        "--ignore-scene-vest-support",
        action="store_true",
        help="Allow missing-vest decisions even when the image has no vest detections.",
    )
    parser.add_argument(
        "--min-scene-vest-count",
        type=int,
        default=1,
        help="Minimum vest detections needed for scene-level vest support.",
    )
    parser.add_argument(
        "--min-vest-scene-confidence",
        type=float,
        default=0.25,
        help="Minimum vest confidence for scene-level vest support.",
    )
    parser.add_argument(
        "--ignore-scene-head-evidence",
        action="store_true",
        help=(
            "Allow missing-vest decisions when the image has no helmet or "
            "uncovered-head detections."
        ),
    )
    parser.add_argument(
        "--min-scene-head-count",
        type=int,
        default=1,
        help="Minimum helmet/head detections needed for scene-level head evidence.",
    )
    parser.add_argument(
        "--vest-torso-containment",
        type=float,
        default=0.50,
        help="Vest containment in torso needed to make a missing vest ambiguous.",
    )
    parser.add_argument(
        "--helmet-head-iou",
        type=float,
        default=0.30,
        help="Unassigned helmet/head IoU needed to make a helmet decision ambiguous.",
    )
    parser.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Do not create original-vs-annotation side-by-side images.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_path = Path(args.associations_json)
    if not source_path.exists():
        print(f"ERROR: associations JSON not found: {source_path}", file=sys.stderr)
        return 2
    if not source_path.is_file():
        print(f"ERROR: associations JSON is not a file: {source_path}", file=sys.stderr)
        return 2

    try:
        violation_config = ViolationConfig(
            min_person_confidence=args.min_person_confidence,
            min_association_score=args.min_association_score,
            min_ppe_evidence_confidence=args.min_ppe_evidence_confidence,
            min_person_height_ratio=args.min_person_height_ratio,
            min_person_visible_ratio=args.min_person_visible_ratio,
            max_person_aspect_ratio=args.max_person_aspect_ratio,
            torso_top_ratio=args.torso_top_ratio,
            torso_bottom_ratio=args.torso_bottom_ratio,
            min_torso_visible_ratio=args.min_torso_visible_ratio,
            max_torso_person_overlap=args.max_torso_person_overlap,
            require_scene_vest_support=not args.ignore_scene_vest_support,
            min_scene_vest_count=args.min_scene_vest_count,
            min_vest_scene_confidence=args.min_vest_scene_confidence,
            require_scene_head_evidence=not args.ignore_scene_head_evidence,
            min_scene_head_count=args.min_scene_head_count,
            vest_torso_containment=args.vest_torso_containment,
            helmet_head_iou=args.helmet_head_iou,
        )
    except ValueError as exc:
        print(f"ERROR: invalid violation configuration: {exc}", file=sys.stderr)
        return 2

    try:
        source_metadata, associations = load_association_results(source_path)
    except Exception as exc:
        print(
            f"ERROR while reading associations JSON: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    if not associations:
        print("ERROR: associations JSON contains no images.", file=sys.stderr)
        return 1

    errors: list[tuple[str, str]] = []
    valid_associations = []
    for result in associations:
        if not result.image_path.exists():
            errors.append((str(result.image_path), "Image file not found"))
            continue
        valid_associations.append(result)
    if not valid_associations:
        print("ERROR: no source images could be found.", file=sys.stderr)
        return 1

    results = []
    for result in valid_associations:
        try:
            results.append(assess_image(result, violation_config))
        except Exception as exc:
            errors.append(
                (str(result.image_path), f"{type(exc).__name__}: {exc}")
            )
    if not results:
        print("ERROR: no images could be assessed.", file=sys.stderr)
        return 1

    print("=" * 72)
    print("SITESENTINEL AI - PHASE 5 WORKER SAFETY VIOLATION INFERENCE")
    print("=" * 72)
    print(f"Source:       {source_path}")
    print(f"Images:       {len(results)}")
    print(f"Output:       {args.output_dir}")
    print(
        "Decision gates: "
        f"person_conf={violation_config.min_person_confidence}, "
        f"assoc={violation_config.min_association_score}, "
        f"ppe_conf={violation_config.min_ppe_evidence_confidence}, "
        f"person_height={violation_config.min_person_height_ratio}, "
        f"torso_visible={violation_config.min_torso_visible_ratio}, "
        f"torso_overlap={violation_config.max_torso_person_overlap}, "
        f"scene_vest={violation_config.require_scene_vest_support}, "
        f"scene_head={violation_config.require_scene_head_evidence}"
    )

    try:
        metadata = write_violation_outputs(
            results=results,
            errors=errors,
            violation_config=violation_config,
            source_metadata=source_metadata,
            source_path=source_path,
            output_dir=args.output_dir,
            save_side_by_side=not args.no_side_by_side,
        )
    except Exception as exc:
        print(f"ERROR while writing outputs: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    totals = metadata["totals"]
    status_counts = totals["status_counts"]
    print("-" * 72)
    print(
        f"Worker candidates: {totals['worker_candidates']} | "
        f"potential violations: {totals['workers_with_potential_violation']} | "
        f"compliant: {totals['workers_compliant']} | "
        f"uncertain: {totals['workers_uncertain']}"
    )
    for status in OVERALL_STATUSES:
        print(f"{status:>32}: {status_counts[status]}")
    helmet_counts = totals["helmet_item_counts"]
    vest_counts = totals["vest_item_counts"]
    print(
        "Helmet items: "
        f"PRESENT={helmet_counts['PRESENT']}, "
        f"POTENTIAL_MISSING={helmet_counts['POTENTIAL_MISSING']}, "
        f"UNCERTAIN={helmet_counts['UNCERTAIN']}"
    )
    print(
        "Vest items:   "
        f"PRESENT={vest_counts['PRESENT']}, "
        f"POTENTIAL_MISSING={vest_counts['POTENTIAL_MISSING']}, "
        f"UNCERTAIN={vest_counts['UNCERTAIN']}"
    )
    if errors:
        print(f"Skipped {len(errors)} image(s) with errors.")
    print(f"Annotated images: {args.output_dir / 'annotated'}")
    print(f"Side-by-sides:    {args.output_dir / 'side_by_side'}")
    print(f"Violations CSV:   {args.output_dir / 'violations.csv'}")
    print(f"Violations JSON:  {args.output_dir / 'violations.json'}")
    print(f"Summary CSV:      {args.output_dir / 'summary.csv'}")
    print(f"Run metadata:     {args.output_dir / 'run_metadata.json'}")
    print("NOTE: potential violations and uncertain cases require human review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
