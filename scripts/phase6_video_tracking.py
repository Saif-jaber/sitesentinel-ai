"""Phase 6 - video tracking and temporal worker-safety assessment CLI.

Examples (from the project root, using the project venv):

    .venv\\Scripts\\python.exe scripts\\phase6_video_tracking.py

    .venv\\Scripts\\python.exe scripts\\phase6_video_tracking.py ^
        --videos "outputs/phase6_video_tracking/test_inputs/sim_single_worker.mp4" ^
        --output-dir "outputs/phase6_video_tracking"

The script uses the existing Phase 3 person/PPE models, ByteTrack person
tracking, Phase 4 association, and Phase 5 violation inference. It does not
retrain anything, require the test split, or claim confirmed violations.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.association import AssociationConfig
from src.detection import DetectionConfig
from src.video.output import write_phase6_outputs
from src.video.pipeline import process_videos
from src.video.temporal import TemporalConfig
from src.video.types import VIDEO_EXTENSIONS, VideoConfig
from src.violation import ViolationConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SiteSentinel AI Phase 6: video tracking and temporal assessment"
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        type=Path,
        default=[],
        help="Explicit video files to process.",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase6_video_tracking" / "test_inputs",
        help="Directory scanned for supported video files when --videos is omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase6_video_tracking",
        help="Output directory.",
    )
    parser.add_argument("--person-model", type=Path, default=None)
    parser.add_argument("--ppe-model", type=Path, default=None)
    parser.add_argument("--person-conf", type=float, default=0.35)
    parser.add_argument("--ppe-conf", type=float, default=0.25)
    parser.add_argument("--person-iou", type=float, default=0.70)
    parser.add_argument("--ppe-iou", type=float, default=0.70)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        help="Ultralytics tracker configuration (ByteTrack by default).",
    )
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--max-processed-frames", type=int, default=0)
    parser.add_argument("--resize-width", type=int, default=0)
    parser.add_argument("--no-annotated", action="store_true")
    parser.add_argument("--no-frames-json", action="store_true")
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
        "--ignore-scene-vest-support",
        action="store_true",
        help="Allow missing-vest decisions without vest-class scene evidence.",
    )
    parser.add_argument("--min-scene-vest-count", type=int, default=1)
    parser.add_argument(
        "--ignore-scene-head-evidence",
        action="store_true",
        help="Allow missing-vest decisions without helmet/head scene evidence.",
    )
    parser.add_argument("--min-scene-head-count", type=int, default=1)
    parser.add_argument("--history-window-frames", type=int, default=15)
    parser.add_argument("--reset-after-lost-frames", type=int, default=30)
    parser.add_argument("--min-potential-observations", type=int, default=3)
    parser.add_argument("--min-potential-ratio", type=float, default=0.60)
    parser.add_argument("--clear-confirm-frames", type=int, default=2)
    return parser.parse_args(argv)


def _collect_videos(args: argparse.Namespace) -> list[Path]:
    videos = [Path(path) for path in args.videos]
    if not videos and args.video_dir is not None:
        video_dir = Path(args.video_dir)
        if video_dir.exists() and video_dir.is_dir():
            videos = sorted(
                path
                for path in video_dir.iterdir()
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
            )
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in videos:
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _configuration(
    detection_config: DetectionConfig,
    association_config: AssociationConfig,
    violation_config: ViolationConfig,
    temporal_config: TemporalConfig,
    video_config: VideoConfig,
) -> dict:
    payload = {
        "detection": asdict(detection_config),
        "association": asdict(association_config),
        "violation": asdict(violation_config),
        "temporal": temporal_config.to_dict(),
        "video": video_config.to_dict(),
    }
    payload["detection"]["person_model"] = str(detection_config.person_model)
    payload["detection"]["ppe_model"] = str(detection_config.ppe_model)
    payload["violation"] = asdict(violation_config)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    videos = _collect_videos(args)
    if not videos:
        print(
            "ERROR: no video files were supplied or found. Use --videos or "
            "--video-dir, or generate the simulated inputs first.",
            file=sys.stderr,
        )
        return 2

    person_model = args.person_model or DetectionConfig().person_model
    ppe_model = args.ppe_model or DetectionConfig().ppe_model
    try:
        detection_config = DetectionConfig(
            person_model=person_model,
            ppe_model=ppe_model,
            person_conf=args.person_conf,
            ppe_conf=args.ppe_conf,
            person_iou=args.person_iou,
            ppe_iou=args.ppe_iou,
            imgsz=args.imgsz,
            device=args.device,
            batch_size=args.batch_size,
        )
        association_config = AssociationConfig()
        violation_config = ViolationConfig(
            min_person_confidence=args.min_person_confidence,
            min_association_score=args.min_association_score,
            min_ppe_evidence_confidence=args.min_ppe_evidence_confidence,
            require_scene_vest_support=not args.ignore_scene_vest_support,
            min_scene_vest_count=args.min_scene_vest_count,
            require_scene_head_evidence=not args.ignore_scene_head_evidence,
            min_scene_head_count=args.min_scene_head_count,
        )
        temporal_config = TemporalConfig(
            history_window_frames=args.history_window_frames,
            reset_after_lost_frames=args.reset_after_lost_frames,
            min_potential_observations=args.min_potential_observations,
            min_potential_ratio=args.min_potential_ratio,
            clear_confirm_frames=args.clear_confirm_frames,
        )
        video_config = VideoConfig(
            tracker=args.tracker,
            frame_skip=args.frame_skip,
            max_processed_frames=args.max_processed_frames,
            resize_width=args.resize_width,
            save_annotated=not args.no_annotated,
            save_frames_json=not args.no_frames_json,
        )
    except ValueError as exc:
        print(f"ERROR: invalid configuration: {exc}", file=sys.stderr)
        return 2

    print("=" * 72)
    print("SITESENTINEL AI - PHASE 6 VIDEO TRACKING AND TEMPORAL ASSESSMENT")
    print("=" * 72)
    print(f"Videos:        {len(videos)}")
    print(f"Output:        {args.output_dir}")
    print(f"Tracker:       {video_config.tracker}")
    print(
        "Temporal:      "
        f"window={temporal_config.history_window_frames}, "
        f"reset_after_lost={temporal_config.reset_after_lost_frames}, "
        f"min_potential={temporal_config.min_potential_observations}, "
        f"ratio={temporal_config.min_potential_ratio}, "
        f"clear_confirm={temporal_config.clear_confirm_frames}"
    )
    print(
        "Video:         "
        f"frame_skip={video_config.frame_skip}, "
        f"max_processed={video_config.max_processed_frames}, "
        f"resize_width={video_config.resize_width}"
    )

    try:
        results, errors, model_load_seconds = process_videos(
            videos,
            args.output_dir,
            detection_config=detection_config,
            association_config=association_config,
            violation_config=violation_config,
            temporal_config=temporal_config,
            video_config=video_config,
        )
    except Exception as exc:
        print(f"ERROR while processing videos: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    configuration = _configuration(
        detection_config,
        association_config,
        violation_config,
        temporal_config,
        video_config,
    )
    configuration["device"] = results[0].performance["device"] if results else args.device
    configuration["tracker"] = video_config.tracker
    try:
        metadata = write_phase6_outputs(
            results,
            errors,
            configuration,
            args.output_dir,
            model_load_seconds=model_load_seconds,
        )
    except Exception as exc:
        print(f"ERROR while writing outputs: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("-" * 72)
    for result in results:
        print(
            f"{result.metadata.path.name}: "
            f"frames {result.processed_frames}/{result.metadata.frame_count} | "
            f"tracks {len(result.track_summaries)} | "
            f"alerts {len(result.alerts)} | "
            f"processing {result.performance['processing_fps']:.2f} fps | "
            f"avg {result.performance['average_frame_ms']:.1f} ms/frame"
        )
        print(f"  output: {result.output_dir}")
    if errors:
        print(f"Errors: {len(errors)}")
        for error in errors:
            print(f"  {error['path']}: {error['error']}")
    totals = metadata["totals"]
    print("-" * 72)
    print(
        f"Totals: videos={totals['videos']} | frames={totals['processed_frames']} | "
        f"tracks={totals['tracks']} | persistent alerts={totals['alerts']} | "
        f"aggregate processing={totals['processing_fps']:.2f} fps"
    )
    print(f"Summary:       {args.output_dir / 'summary.csv'}")
    print(f"Alerts:        {args.output_dir / 'alerts.csv'}")
    print(f"Run metadata:  {args.output_dir / 'run_metadata.json'}")
    print(
        "NOTE: temporally persistent potential violations are not confirmed "
        "violations and require human review."
    )
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
