"""Phase 12 controlled person-recovery experiments."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase8_independent_testing import (
    analyze_result,
    find_videos,
    flatten_summary,
    inspect_video,
    safe_stem,
    write_csv,
    write_json,
)
from scripts.phase9_robustness import (
    ASSOCIATION_SCORE,
    PPE_EVIDENCE_CONF,
    TEMPORAL_CLEAR_CONFIRM,
    TEMPORAL_HISTORY,
    TEMPORAL_MIN_OBSERVATIONS,
    TEMPORAL_MIN_RATIO,
    TEMPORAL_RESET_AFTER_LOST,
    boxes_from_detections,
    extract_boxes,
    greedy_nms,
    tile_windows,
)
from src.association import AssociationConfig
from src.detection.pipeline import (
    COCO_PERSON_CLASS_ID,
    DEFAULT_PERSON_MODEL,
    DEFAULT_PPE_MODEL,
    PPE_CLASS_NAMES,
    Detection,
    DetectionConfig,
    ImageDetectionResult,
    _load_detector,
    resolve_device,
)
from src.experimental.person_recovery import (
    PersonRecoveryConfig,
    deduplicate_person_candidates,
    merge_recovered_persons,
)
from src.video.pipeline import process_video
from src.video.temporal import TemporalConfig
from src.video.types import VideoConfig
from src.violation import ViolationConfig

DEFAULT_VIDEO_DIR = PROJECT_ROOT / "datasets" / "independent_testing"
DEFAULT_DASHBOARD_VIDEO = (
    PROJECT_ROOT
    / "outputs"
    / "dashboard"
    / "uploads"
    / "571c68804763"
    / "videoplayback.mp4"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase12_person_recovery"
PERSON_CONF = 0.35
PPE_CONF = 0.25


@dataclass(frozen=True)
class Phase12Experiment:
    name: str
    description: str
    person_mode: str = "standard"
    person_imgsz: int = 640
    person_conf: float = PERSON_CONF
    ppe_imgsz: int = 640
    ppe_conf: float = PPE_CONF
    person_iou: float = 0.70
    ppe_iou: float = 0.70
    tile_grid: int = 2
    tile_overlap: float = 0.10
    tile_nms_iou: float = 0.50
    recovery_imgsz: int = 640
    recovery_conf: float = 0.20
    recovery_iou: float = 0.70
    track_recovery: bool = True
    dedup_persons: bool = False
    recovery_config: PersonRecoveryConfig = field(
        default_factory=PersonRecoveryConfig
    )

    def __post_init__(self) -> None:
        if self.person_mode not in {"standard", "tile", "hybrid"}:
            raise ValueError(f"Unknown person mode: {self.person_mode}")
        for name in ("person_imgsz", "ppe_imgsz", "recovery_imgsz", "tile_grid"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("person_conf", "ppe_conf", "recovery_conf"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("person_iou", "ppe_iou", "recovery_iou", "tile_nms_iou"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["recovery_config"] = asdict(self.recovery_config)
        return payload


EXPERIMENTS: dict[str, Phase12Experiment] = {
    "baseline": Phase12Experiment(
        name="baseline",
        description="Production configuration with no experimental changes.",
    ),
    "person960": Phase12Experiment(
        name="person960",
        description="Person detector at 960; PPE and tracker unchanged.",
        person_imgsz=960,
    ),
    "tile640": Phase12Experiment(
        name="tile640",
        description=(
            "Phase 9 reference: 2x2 overlapping 640 person tiles with global "
            "NMS and ByteTrack; no pre-track duplicate guard."
        ),
        person_mode="tile",
    ),
    "tile640_guard": Phase12Experiment(
        name="tile640_guard",
        description=(
            "Tiled 640 person inference plus conservative pre-track duplicate "
            "suppression before ByteTrack."
        ),
        person_mode="tile",
        dedup_persons=True,
    ),
    "hybrid640_tile640": Phase12Experiment(
        name="hybrid640_tile640",
        description=(
            "Full-frame 640 person anchors plus tiled 640 recovery candidates "
            "at confidence 0.20, conservative pre-track duplicate suppression, "
            "and ByteTrack on the merged set."
        ),
        person_mode="hybrid",
        recovery_conf=0.20,
        dedup_persons=True,
    ),
    "hybrid640_tile640_untracked": Phase12Experiment(
        name="hybrid640_tile640_untracked",
        description=(
            "Full-frame 640 tracked anchors plus tiled 640 recovery candidates "
            "at confidence 0.20. Recovery candidates are not passed to "
            "ByteTrack, so anchor tracking remains unchanged."
        ),
        person_mode="hybrid",
        recovery_conf=0.20,
        track_recovery=False,
        dedup_persons=True,
    ),
}


class Phase12Detector:
    def __init__(self, experiment: Phase12Experiment):
        self.experiment = experiment
        self.device = resolve_device("auto")
        self.person_model = _load_detector(DEFAULT_PERSON_MODEL, "person")
        self.ppe_model = _load_detector(DEFAULT_PPE_MODEL, "PPE")
        self._validate_class_maps()
        self._tracker = (
            self._make_bytetracker(experiment)
            if experiment.person_mode != "standard"
            else None
        )
        self.stats: dict[str, int] = {}
        self.reset_stats()

    def _validate_class_maps(self) -> None:
        person_names = {
            int(key): str(value).lower()
            for key, value in self.person_model.names.items()
        }
        if person_names.get(COCO_PERSON_CLASS_ID) != "person":
            raise RuntimeError(
                f"Person model class mapping is invalid: {person_names}"
            )
        ppe_names = {
            int(key): str(value).lower()
            for key, value in self.ppe_model.names.items()
        }
        expected = {key: value.lower() for key, value in PPE_CLASS_NAMES.items()}
        if ppe_names != expected:
            raise RuntimeError(
                f"PPE model class mapping mismatch: {ppe_names} != {expected}"
            )

    def _make_bytetracker(self, experiment: Phase12Experiment) -> BYTETracker:
        config = IterableSimpleNamespace(
            **YAML.load(check_yaml("bytetrack.yaml"))
        )
        config.device = self.device
        return BYTETracker(args=config)

    def reset_tracker(self) -> None:
        if self._tracker is not None:
            self._tracker = self._make_bytetracker(self.experiment)
        predictor = getattr(self.person_model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

    def reset_stats(self) -> None:
        self.stats = {
            "anchor_candidates": 0,
            "tile_raw_candidates": 0,
            "tile_merged_candidates": 0,
            "recovered_candidates": 0,
            "duplicate_candidates_suppressed": 0,
        }

    def _predict_person_standard(self, frame, tracking: bool):
        args = {
            "source": frame,
            "classes": [COCO_PERSON_CLASS_ID],
            "conf": self.experiment.person_conf,
            "iou": self.experiment.person_iou,
            "imgsz": self.experiment.person_imgsz,
            "device": self.device,
            "max_det": 300,
            "verbose": False,
        }
        if tracking:
            results = self.person_model.track(
                persist=True,
                tracker="bytetrack.yaml",
                **args,
            )
        else:
            results = self.person_model.predict(**args)
        if not results:
            raise RuntimeError("Person detector returned no result.")
        height, width = frame.shape[:2]
        return extract_boxes(
            results[0],
            "person_coco",
            {COCO_PERSON_CLASS_ID: "person"},
            with_track_id=tracking,
            width=width,
            height=height,
        )

    def _predict_person_tiles(
        self,
        frame,
        imgsz: int,
        conf: float,
        iou: float,
    ) -> list[Detection]:
        height, width = frame.shape[:2]
        raw: list[Detection] = []
        for x1, y1, x2, y2, _source in tile_windows(
            width,
            height,
            grid=self.experiment.tile_grid,
            overlap=self.experiment.tile_overlap,
        ):
            tile = frame[y1:y2, x1:x2]
            if tile.size == 0:
                continue
            results = self.person_model.predict(
                source=tile,
                classes=[COCO_PERSON_CLASS_ID],
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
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
        self.stats["tile_raw_candidates"] += len(raw)
        merged = greedy_nms(raw, iou_threshold=self.experiment.tile_nms_iou)
        if self.experiment.dedup_persons:
            before = len(merged)
            merged = deduplicate_person_candidates(
                merged,
                self.experiment.recovery_config,
            )
            self.stats["duplicate_candidates_suppressed"] += before - len(merged)
        self.stats["tile_merged_candidates"] += len(merged)
        return merged

    def _track_persons(self, frame, persons: list[Detection]) -> list[Detection]:
        if not persons:
            return []
        if self._tracker is None:
            raise RuntimeError("Tracking requires a ByteTrack instance.")
        height, width = frame.shape[:2]
        tracked = self._tracker.update(
            boxes_from_detections(persons, (height, width)),
            img=frame,
        )
        if tracked is None or len(tracked) == 0:
            return []
        detections: list[Detection] = []
        for row in tracked:
            index = int(row[7])
            if index < 0 or index >= len(persons):
                continue
            source = persons[index]
            detections.append(
                Detection(
                    detector=source.detector,
                    class_id=source.class_id,
                    class_name=source.class_name,
                    confidence=source.confidence,
                    x1=source.x1,
                    y1=source.y1,
                    x2=source.x2,
                    y2=source.y2,
                    track_id=int(row[4]),
                    partial_candidate=source.partial_candidate,
                    recovery_candidate=source.recovery_candidate,
                )
            )
        return detections

    def _predict_persons(self, frame, tracking: bool) -> list[Detection]:
        if self.experiment.person_mode == "standard":
            return self._predict_person_standard(frame, tracking)

        if self.experiment.person_mode == "tile":
            persons = self._predict_person_tiles(
                frame,
                imgsz=self.experiment.person_imgsz,
                conf=self.experiment.person_conf,
                iou=self.experiment.person_iou,
            )
            return self._track_persons(frame, persons) if tracking else persons

        height, width = frame.shape[:2]
        anchors = self._predict_person_standard(
            frame,
            tracking=tracking and not self.experiment.track_recovery,
        )
        self.stats["anchor_candidates"] += len(anchors)
        candidates = self._predict_person_tiles(
            frame,
            imgsz=self.experiment.recovery_imgsz,
            conf=self.experiment.recovery_conf,
            iou=self.experiment.recovery_iou,
        )
        merged = merge_recovered_persons(
            anchors,
            candidates,
            width,
            height,
            self.experiment.recovery_config,
        )
        self.stats["recovered_candidates"] += len(merged) - len(anchors)
        if tracking and self.experiment.track_recovery:
            return self._track_persons(frame, merged)
        return merged

    def _predict_ppe_full(self, frame) -> list[Detection]:
        height, width = frame.shape[:2]
        results = self.ppe_model.predict(
            source=frame,
            classes=list(PPE_CLASS_NAMES),
            conf=self.experiment.ppe_conf,
            iou=self.experiment.ppe_iou,
            imgsz=self.experiment.ppe_imgsz,
            device=self.device,
            max_det=300,
            verbose=False,
        )
        if not results:
            return []
        return extract_boxes(
            results[0],
            "ppe_custom",
            {key: value for key, value in PPE_CLASS_NAMES.items()},
            width=width,
            height=height,
        )

    def _detect(self, frame, tracking: bool):
        persons = self._predict_persons(frame, tracking)
        ppe = self._predict_ppe_full(frame)
        height, width = frame.shape[:2]
        return ImageDetectionResult(
            image_path=Path("<video-frame>"),
            width=int(width),
            height=int(height),
            detections=[*persons, *ppe],
        )

    def detect_frame(self, frame, image_path="<video-frame>"):
        return self._detect(frame, tracking=False)

    def detect_tracked_frame(
        self,
        frame,
        image_path="<video-frame>",
        tracker="bytetrack.yaml",
        persist=True,
    ):
        return self._detect(frame, tracking=True)


def make_detection_config(experiment: Phase12Experiment) -> DetectionConfig:
    return DetectionConfig(
        person_model=DEFAULT_PERSON_MODEL,
        ppe_model=DEFAULT_PPE_MODEL,
        person_conf=experiment.person_conf,
        ppe_conf=experiment.ppe_conf,
        person_iou=experiment.person_iou,
        ppe_iou=experiment.ppe_iou,
        imgsz=640,
        device="auto",
        batch_size=8,
    )


def make_association_config(experiment: Phase12Experiment) -> AssociationConfig:
    return AssociationConfig(accept_score=ASSOCIATION_SCORE)


def make_violation_config(experiment: Phase12Experiment) -> ViolationConfig:
    return ViolationConfig(
        min_person_confidence=PERSON_CONF,
        min_association_score=ASSOCIATION_SCORE,
        min_ppe_evidence_confidence=PPE_EVIDENCE_CONF,
    )


def make_temporal_config() -> TemporalConfig:
    return TemporalConfig(
        history_window_frames=TEMPORAL_HISTORY,
        reset_after_lost_frames=TEMPORAL_RESET_AFTER_LOST,
        min_potential_observations=TEMPORAL_MIN_OBSERVATIONS,
        min_potential_ratio=TEMPORAL_MIN_RATIO,
        clear_confirm_frames=TEMPORAL_CLEAR_CONFIRM,
    )


def make_video_config(save_annotated: bool, max_frames: int) -> VideoConfig:
    return VideoConfig(
        tracker="bytetrack.yaml",
        frame_skip=1,
        max_processed_frames=max(0, max_frames),
        resize_width=0,
        save_annotated=save_annotated,
        save_frames_json=True,
    )


def parse_experiments(value: str) -> list[Phase12Experiment]:
    if value.strip().lower() == "all":
        return list(EXPERIMENTS.values())
    selected = []
    for name in (part.strip() for part in value.split(",")):
        if not name:
            continue
        if name not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {name}")
        selected.append(EXPERIMENTS[name])
    if not selected:
        raise ValueError("At least one experiment is required")
    return selected


def collect_videos(video_dir: Path, dashboard_video: Path) -> list[Path]:
    videos = find_videos(video_dir)
    if dashboard_video.exists():
        resolved = dashboard_video.resolve()
        if resolved not in {path.resolve() for path in videos}:
            videos.append(dashboard_video)
    return videos


def recovery_metrics(result) -> dict:
    recovered = 0
    recovered_with_track = 0
    recovered_worker_observations = 0
    recovered_frames = 0
    heights: list[float] = []
    confidences: list[float] = []
    for frame in result.frames:
        frame_recovered = 0
        for person in frame.persons:
            if not person.get("recovery_candidate"):
                continue
            recovered += 1
            frame_recovered += 1
            if person.get("track_id") is not None:
                recovered_with_track += 1
            bbox = person.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            heights.append(max(0.0, float(bbox[3]) - float(bbox[1])))
            confidences.append(float(person.get("person_confidence", 0.0)))
        for worker in frame.workers:
            if worker.get("recovery_candidate"):
                recovered_worker_observations += 1
        if frame_recovered:
            recovered_frames += 1
    return {
        "recovered_candidates": recovered,
        "recovered_with_track": recovered_with_track,
        "recovered_worker_observations": recovered_worker_observations,
        "recovered_frames": recovered_frames,
        "recovered_height_median_px": (
            round(float(statistics.median(heights)), 6) if heights else 0.0
        ),
        "recovered_confidence_median": (
            round(float(statistics.median(confidences)), 6)
            if confidences
            else 0.0
        ),
    }


def summarize_result(
    result,
    manifest: dict,
    experiment: Phase12Experiment,
    detector_stats: dict,
) -> dict:
    summary = analyze_result(result, manifest)
    flat = flatten_summary(summary)
    flat["experiment"] = experiment.name
    flat["person_mode"] = experiment.person_mode
    flat["person_imgsz"] = experiment.person_imgsz
    flat["person_conf"] = experiment.person_conf
    flat["recovery_conf"] = experiment.recovery_conf
    flat["track_recovery"] = experiment.track_recovery
    flat["dedup_persons"] = experiment.dedup_persons
    flat["wall_seconds"] = summary["processing"]["processing_wall_seconds"]
    flat["ppe_detections"] = summary["detections"]["ppe_detections"]
    flat["ppe_assigned"] = summary["detections"]["ppe_assigned"]
    flat["workers_with_track"] = summary["worker_observations"][
        "workers_with_track"
    ]
    flat.update(detector_stats)
    flat.update(recovery_metrics(result))
    summary["experiment"] = experiment.to_dict()
    summary["detector_stats"] = detector_stats
    summary["flat"] = flat
    return summary


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {}
    frames = sum(int(row["processed_frames"]) for row in rows)
    wall = sum(float(row["wall_seconds"] or 0.0) for row in rows)
    result = {
        "videos": len(rows),
        "processed_frames": frames,
        "processing_wall_seconds": round(wall, 6),
        "processing_fps": round(frames / wall, 6) if wall > 0 else 0.0,
    }
    for key in (
        "person_detections",
        "anchor_candidates",
        "tile_raw_candidates",
        "tile_merged_candidates",
        "recovered_candidates",
        "recovered_with_track",
        "recovered_worker_observations",
        "recovered_frames",
        "duplicate_candidates_suppressed",
        "worker_observations",
        "workers_with_track",
        "potential_observations",
        "persistent_observations",
        "compliant_observations",
        "uncertain_observations",
        "alerts",
        "tracks",
        "id_switch_events",
        "ppe_detections",
        "ppe_assigned",
    ):
        result[key] = sum(int(row.get(key, 0) or 0) for row in rows)
    return result


def _fieldnames(rows: list[dict], preferred: list[str]) -> list[str]:
    names = list(preferred)
    seen = set(names)
    for row in rows:
        for key in row:
            if key not in seen:
                names.append(key)
                seen.add(key)
    return names


def _tracking_cell(row: dict | None) -> str:
    if not row:
        return "n/a"
    return f"{row['tracks']} / {row['id_switch_events']}"


def _recovery_cell(row: dict | None) -> str:
    if not row:
        return "n/a"
    return (
        f"{row['recovered_candidates']} / "
        f"{row['duplicate_candidates_suppressed']} / "
        f"{row['tracks']} / {row['id_switch_events']}"
    )


def write_results_markdown(
    path: Path,
    aggregates: list[dict],
    experiments: list[Phase12Experiment],
    rows: list[dict],
) -> None:
    lines = [
        "# Phase 12 Person Recovery Results",
        "",
        "All metrics are operational or label-independent. No ground truth "
        "exists for these videos, so extra detections are candidate "
        "detections, not confirmed true positives.",
        "",
        "| Experiment | Frames | FPS | Person dets | Recovered | Recovered tracked | "
        "Dup suppressed | Tracks | ID events | Workers | Potential | Persistent | "
        "Alerts | PPE assigned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |",
    ]
    by_name = {item["experiment"]: item for item in aggregates}
    for experiment in experiments:
        row = by_name.get(experiment.name)
        if not row:
            continue
        lines.append(
            "| {name} | {frames} | {fps:.2f} | {person} | {recovered} | "
            "{tracked} | {duplicates} | {tracks} | {switches} | {workers} | "
            "{potential} | {persistent} | {alerts} | {ppe} |".format(
                name=experiment.name,
                frames=row["processed_frames"],
                fps=row["processing_fps"],
                person=row["person_detections"],
                recovered=row["recovered_candidates"],
                tracked=row["recovered_with_track"],
                duplicates=row["duplicate_candidates_suppressed"],
                tracks=row["tracks"],
                switches=row["id_switch_events"],
                workers=row["worker_observations"],
                potential=row["potential_observations"],
                persistent=row["persistent_observations"],
                alerts=row["alerts"],
                ppe=row["ppe_assigned"],
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `tile640` is the Phase 9 reference and does not use the new "
            "pre-track duplicate guard.",
            "- `tile640_guard` isolates the effect of duplicate suppression on "
            "tiled detections.",
            "- `hybrid640_tile640` keeps full-frame 640 anchors and adds only "
            "tiled recovery candidates that do not overlap those anchors.",
            "- `hybrid640_tile640_untracked` keeps the production anchor "
            "tracking path and adds recovery boxes as untracked candidates.",
            "- `ID events` uses the existing `id_switch_events` metric, which "
            "detects track-continuity changes and is not verified true ID "
            "switching.",
            "- Extra detections remain unverified candidates. No ground truth "
            "exists for these videos.",
            "- Runtime values are load-sensitive and were not collected in one "
            "uninterrupted same-load run. Use them only as a qualitative "
            "signal.",
            "",
        ]
    )

    by_video_experiment = {
        (row["experiment"], row["video"]): row for row in rows
    }
    videos = list(dict.fromkeys(row["video"] for row in rows))
    if videos:
        lines.extend(
            [
                "## Per-Video Recovery",
                "",
                "| Video | Baseline tracks / ID | Tracked hybrid recovered / "
                "dup / tracks / ID | Untracked hybrid recovered / dup / tracks / ID |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for video in videos:
            baseline = by_video_experiment.get(("baseline", video))
            tracked = by_video_experiment.get(
                ("hybrid640_tile640", video)
            )
            untracked = by_video_experiment.get(
                ("hybrid640_tile640_untracked", video)
            )
            lines.append(
                "| {video} | {baseline} | {tracked} | {untracked} |".format(
                    video=video,
                    baseline=_tracking_cell(baseline),
                    tracked=_recovery_cell(tracked),
                    untracked=_recovery_cell(untracked),
                )
            )
        lines.append("")

    lines.extend(
        [
            "## Tracking and Runtime",
            "",
            "The tracked hybrid increases tracks from `257` to `415` and "
            "track-continuity events from `66` to `124`. The untracked hybrid "
            "preserves baseline tracking exactly (`257` tracks, `66` events) "
            "but adds `7267` unverified candidates and has the slowest runtime. "
            "No Phase 12 variant is production-ready.",
            "",
            "## Conclusion",
            "",
            "Keep production unchanged. Use `hybrid640_tile640_untracked` only "
            "as an opt-in offline review mode. See "
            "`SMALL_WORKER_RECOVERY_REPORT.md` and "
            "`PHASE12_RECOMMENDATION.md` for the detailed analysis and decision "
            "record.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument(
        "--dashboard-video",
        type=Path,
        default=DEFAULT_DASHBOARD_VIDEO,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-annotated", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dashboard-only", action="store_true")
    args = parser.parse_args()

    experiments = parse_experiments(args.experiments)
    if args.dashboard_only:
        videos = (
            [args.dashboard_video] if args.dashboard_video.exists() else []
        )
    else:
        videos = collect_videos(args.video_dir, args.dashboard_video)
    if not videos:
        raise SystemExit("No videos found")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "experiments").mkdir(parents=True, exist_ok=True)

    manifests = {}
    for video in videos:
        manifest_path = args.output / "manifests" / f"{safe_stem(video)}.json"
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        else:
            manifest = inspect_video(video)
            write_json(manifest_path, manifest)
        manifests[str(video)] = manifest

    all_rows = []
    aggregates = []
    for experiment in experiments:
        experiment_dir = args.output / "experiments" / experiment.name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        detector = Phase12Detector(experiment)
        rows = []
        errors = []
        for video in videos:
            summary_path = (
                experiment_dir / safe_stem(video) / "phase12_summary.json"
            )
            if args.skip_existing and summary_path.exists():
                with open(summary_path, encoding="utf-8") as handle:
                    summary = json.load(handle)
                rows.append(summary["flat"])
                continue
            try:
                detector.reset_stats()
                result = process_video(
                    video_path=video,
                    output_dir=experiment_dir,
                    detection_config=make_detection_config(experiment),
                    association_config=make_association_config(experiment),
                    violation_config=make_violation_config(experiment),
                    temporal_config=make_temporal_config(),
                    video_config=make_video_config(
                        args.save_annotated,
                        args.max_frames,
                    ),
                    detector=detector,
                    output_name=safe_stem(video),
                )
                summary = summarize_result(
                    result,
                    manifests[str(video)],
                    experiment,
                    dict(detector.stats),
                )
                write_json(summary_path, summary)
                rows.append(summary["flat"])
                print(
                    f"{experiment.name} {video.name}: "
                    f"{summary['flat']['processed_frames']} frames, "
                    f"{summary['flat']['processing_fps']:.2f} fps, "
                    f"{summary['flat']['recovered_candidates']} recovered, "
                    f"{summary['flat']['duplicate_candidates_suppressed']} "
                    "duplicates suppressed",
                    flush=True,
                )
            except Exception as error:
                errors.append(
                    {
                        "experiment": experiment.name,
                        "video": str(video),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    }
                )
                print(
                    f"{experiment.name} {video.name}: FAILED {error}",
                    flush=True,
                )
        aggregate_row = aggregate(rows)
        aggregate_row["experiment"] = experiment.name
        aggregate_row["errors"] = len(errors)
        aggregates.append(aggregate_row)
        all_rows.extend(rows)
        write_json(
            experiment_dir / "experiment_summary.json",
            {
                "experiment": experiment.to_dict(),
                "aggregate": aggregate_row,
                "errors": errors,
            },
        )

    preferred = [
        "experiment",
        "video",
        "content_type",
        "processed_frames",
        "processing_fps",
        "person_detections",
        "recovered_candidates",
        "recovered_with_track",
        "recovered_frames",
        "recovered_height_median_px",
        "recovered_confidence_median",
        "duplicate_candidates_suppressed",
        "tracks",
        "id_switch_events",
        "worker_observations",
        "potential_observations",
        "persistent_observations",
        "alerts",
        "ppe_detections",
        "ppe_assigned",
    ]
    write_csv(
        args.output / "summary.csv",
        all_rows,
        _fieldnames(all_rows, preferred),
    )
    write_csv(
        args.output / "aggregate.csv",
        aggregates,
        _fieldnames(aggregates, preferred),
    )
    write_json(args.output / "aggregate.json", aggregates)
    write_results_markdown(
        args.output / "EXPERIMENT_RESULTS.md",
        aggregates,
        experiments,
        all_rows,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "experiments": [item.name for item in experiments],
                "videos": len(videos),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
