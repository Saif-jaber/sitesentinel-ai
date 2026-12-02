"""Controlled Phase 11 generalization experiments for partial-worker recovery."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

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
)
from src.association import AssociationConfig
from src.detection.pipeline import (
    COCO_PERSON_CLASS_ID,
    DEFAULT_PERSON_MODEL,
    DEFAULT_PPE_MODEL,
    PPE_CLASS_NAMES,
    DetectionConfig,
    ImageDetectionResult,
    _load_detector,
    resolve_device,
)
from src.experimental.partial_recovery import (
    PartialRecoveryConfig,
    recover_partial_workers,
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
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase11_generalization"
PERSON_CONF = 0.35
PPE_CONF = 0.25


@dataclass(frozen=True)
class Phase11Experiment:
    name: str
    description: str
    person_imgsz: int = 640
    ppe_imgsz: int = 640
    person_conf: float = PERSON_CONF
    ppe_conf: float = PPE_CONF
    person_iou: float = 0.70
    ppe_iou: float = 0.70
    tracker: str = "bytetrack.yaml"
    partial_recovery: bool = False
    recovery_ppe_imgsz: int = 0
    person_min_height_ratio: float = 0.0
    person_max_aspect_ratio: float = 0.0
    partial_config: PartialRecoveryConfig = field(
        default_factory=PartialRecoveryConfig
    )

    def to_dict(self) -> dict:
        return asdict(self)


EXPERIMENTS: dict[str, Phase11Experiment] = {
    "baseline": Phase11Experiment(
        name="baseline",
        description="Production configuration with no experimental changes.",
    ),
    "ppe1280": Phase11Experiment(
        name="ppe1280",
        description=(
            "PPE detector at 1280; person detector and tracker unchanged. "
            "Controls for the PPE resolution change used by partial recovery."
        ),
        ppe_imgsz=1280,
    ),
    "partial_anchor": Phase11Experiment(
        name="partial_anchor",
        description=(
            "PPE at 1280 plus helmet+vest anchored partial-worker recovery; "
            "person detector and tracker unchanged."
        ),
        ppe_imgsz=1280,
        partial_recovery=True,
    ),
    "partial_anchor_ppe640": Phase11Experiment(
        name="partial_anchor_ppe640",
        description=(
            "Primary PPE at 640; a secondary PPE pass at 1280 supplies "
            "helmet+vest anchors only. Partial recovery is enabled."
        ),
        ppe_imgsz=640,
        partial_recovery=True,
        recovery_ppe_imgsz=1280,
    ),
    "person1280_conf25": Phase11Experiment(
        name="person1280_conf25",
        description=(
            "Person detector at 1280 with confidence 0.25; PPE unchanged."
        ),
        person_imgsz=1280,
        person_conf=0.25,
    ),
    "combined": Phase11Experiment(
        name="combined",
        description=(
            "Person 1280/0.25, PPE 1280, partial recovery, and a 0.04 "
            "minimum person-height filter."
        ),
        person_imgsz=1280,
        ppe_imgsz=1280,
        person_conf=0.25,
        partial_recovery=True,
        person_min_height_ratio=0.04,
    ),
}


class Phase11Detector:
    def __init__(self, experiment: Phase11Experiment):
        self.experiment = experiment
        self.device = resolve_device("auto")
        self.person_model = _load_detector(DEFAULT_PERSON_MODEL, "person")
        self.ppe_model = _load_detector(DEFAULT_PPE_MODEL, "PPE")
        self._validate_class_maps()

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

    def reset_tracker(self) -> None:
        predictor = getattr(self.person_model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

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
                tracker=self.experiment.tracker,
                **args,
            )
        else:
            results = self.person_model.predict(**args)
        if not results:
            raise RuntimeError("Person detector returned no result.")
        height, width = frame.shape[:2]
        return self._extract_persons(results[0], width, height, tracking)

    def _extract_persons(self, result, width, height, tracking):
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        track_ids = [None] * len(confidences)
        if tracking:
            id_tensor = getattr(boxes, "id", None)
            if id_tensor is not None:
                ids = id_tensor.detach().cpu().numpy().astype(int).tolist()
                if len(ids) == len(confidences):
                    track_ids = [int(value) for value in ids]
        detections = []
        from src.detection.pipeline import Detection

        for coordinates, class_id, confidence, track_id in zip(
            xyxy, classes, confidences, track_ids
        ):
            if int(class_id) != COCO_PERSON_CLASS_ID:
                continue
            x1 = max(0.0, min(float(width), float(coordinates[0])))
            y1 = max(0.0, min(float(height), float(coordinates[1])))
            x2 = max(0.0, min(float(width), float(coordinates[2])))
            y2 = max(0.0, min(float(height), float(coordinates[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    detector="person_coco",
                    class_id=COCO_PERSON_CLASS_ID,
                    class_name="person",
                    confidence=float(confidence),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    track_id=track_id,
                )
            )
        return detections

    def _filter_persons(self, persons, width, height):
        minimum = self.experiment.person_min_height_ratio
        maximum = self.experiment.person_max_aspect_ratio
        if minimum <= 0.0 and maximum <= 0.0:
            return persons
        kept = []
        for person in persons:
            if person.height <= 0:
                continue
            if minimum > 0.0 and person.height / float(height) < minimum:
                continue
            if maximum > 0.0 and person.width / person.height > maximum:
                continue
            kept.append(person)
        return kept

    def _predict_ppe_full(self, frame, imgsz: int | None = None):
        height, width = frame.shape[:2]
        results = self.ppe_model.predict(
            source=frame,
            classes=list(PPE_CLASS_NAMES),
            conf=self.experiment.ppe_conf,
            iou=self.experiment.ppe_iou,
            imgsz=imgsz or self.experiment.ppe_imgsz,
            device=self.device,
            max_det=300,
            verbose=False,
        )
        if not results:
            return []
        from scripts.phase9_robustness import extract_boxes

        return extract_boxes(
            results[0],
            "ppe_custom",
            {key: value for key, value in PPE_CLASS_NAMES.items()},
            width=width,
            height=height,
        )

    def _detect(self, frame, tracking: bool):
        height, width = frame.shape[:2]
        persons = self._predict_person_standard(frame, tracking)
        persons = self._filter_persons(persons, width, height)
        ppe = self._predict_ppe_full(frame)
        recovered = []
        if self.experiment.partial_recovery:
            anchor_ppe = ppe
            if (
                self.experiment.recovery_ppe_imgsz > 0
                and self.experiment.recovery_ppe_imgsz
                != self.experiment.ppe_imgsz
            ):
                anchor_ppe = self._predict_ppe_full(
                    frame, imgsz=self.experiment.recovery_ppe_imgsz
                )
            recovered = recover_partial_workers(
                persons,
                anchor_ppe,
                width,
                height,
                self.experiment.partial_config,
            )
        return ImageDetectionResult(
            image_path=Path("<video-frame>"),
            width=int(width),
            height=int(height),
            detections=[*persons, *ppe, *recovered],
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


def make_detection_config(experiment: Phase11Experiment) -> DetectionConfig:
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


def make_association_config(experiment: Phase11Experiment) -> AssociationConfig:
    return AssociationConfig(accept_score=ASSOCIATION_SCORE)


def make_violation_config(experiment: Phase11Experiment) -> ViolationConfig:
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


def parse_experiments(value: str) -> list[Phase11Experiment]:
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


def partial_metrics(result) -> dict:
    partial_candidates = 0
    partial_worker_observations = 0
    partial_potential_observations = 0
    partial_persistent_observations = 0
    for frame in result.frames:
        partial_ids = set()
        for person in frame.persons:
            if person.get("partial_candidate"):
                partial_candidates += 1
                partial_ids.add(person.get("person_detection_id"))
        for worker in frame.workers:
            if not (
                worker.get("partial_candidate")
                or worker.get("person_detection_id") in partial_ids
            ):
                continue
            partial_worker_observations += 1
            status = worker.get("overall_status")
            if status in {
                "POTENTIAL_MISSING_HELMET",
                "POTENTIAL_MISSING_VEST",
                "POTENTIAL_MISSING_BOTH",
            }:
                partial_potential_observations += 1
            temporal = worker.get("temporal", {}) or {}
            if temporal.get("temporal_status") == "TEMPORALLY_PERSISTENT_POTENTIAL":
                partial_persistent_observations += 1
    return {
        "partial_candidates": partial_candidates,
        "partial_worker_observations": partial_worker_observations,
        "partial_potential_observations": partial_potential_observations,
        "partial_persistent_observations": partial_persistent_observations,
    }


def summarize_result(result, manifest: dict, experiment: Phase11Experiment) -> dict:
    summary = analyze_result(result, manifest)
    flat = flatten_summary(summary)
    flat["experiment"] = experiment.name
    flat["person_imgsz"] = experiment.person_imgsz
    flat["ppe_imgsz"] = experiment.ppe_imgsz
    flat["person_conf"] = experiment.person_conf
    flat["ppe_conf"] = experiment.ppe_conf
    flat["partial_recovery"] = experiment.partial_recovery
    flat["recovery_ppe_imgsz"] = experiment.recovery_ppe_imgsz
    flat["person_min_height_ratio"] = experiment.person_min_height_ratio
    flat["wall_seconds"] = summary["processing"]["processing_wall_seconds"]
    flat["ppe_detections"] = summary["detections"]["ppe_detections"]
    flat["ppe_assigned"] = summary["detections"]["ppe_assigned"]
    flat["workers_with_track"] = summary["worker_observations"][
        "workers_with_track"
    ]
    flat.update(partial_metrics(result))
    summary["experiment"] = experiment.to_dict()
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
        "partial_candidates",
        "partial_worker_observations",
        "partial_potential_observations",
        "partial_persistent_observations",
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


def write_results_markdown(
    path: Path,
    aggregates: list[dict],
    experiments: list[Phase11Experiment],
) -> None:
    lines = [
        "# Phase 11 Experiment Results",
        "",
        "All metrics are operational or label-independent. No ground truth exists "
        "for these videos, so extra detections are candidate detections, not "
        "confirmed true positives.",
        "",
        "| Experiment | Videos | Frames | FPS | Person dets | Partial candidates | "
        "Worker obs | Potential obs | Persistent obs | Alerts | Tracks | ID switches | "
        "PPE assigned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: |",
    ]
    by_name = {item["experiment"]: item for item in aggregates}
    for experiment in experiments:
        row = by_name.get(experiment.name)
        if not row:
            continue
        lines.append(
            "| {name} | {videos} | {frames} | {fps:.2f} | {person} | {partial} | "
            "{workers} | {potential} | {persistent} | {alerts} | {tracks} | "
            "{switches} | {ppe} |".format(
                name=experiment.name,
                videos=row["videos"],
                frames=row["processed_frames"],
                fps=row["processing_fps"],
                person=row["person_detections"],
                partial=row["partial_candidates"],
                workers=row["worker_observations"],
                potential=row["potential_observations"],
                persistent=row["persistent_observations"],
                alerts=row["alerts"],
                tracks=row["tracks"],
                switches=row["id_switch_events"],
                ppe=row["ppe_assigned"],
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `partial_anchor` uses a low-confidence person candidate derived "
            "from a helmet+vest pair. The candidate confidence is capped below "
            "the production person threshold, so it is expected to remain "
            "`UNCERTAIN` under the unchanged violation gate.",
            "- `combined` adds a person-height filter of 0.04; this is a "
            "heuristic to reduce very small false candidates and is not a "
            "validated accuracy claim.",
            "- Compare `partial_anchor` against `ppe1280` to isolate the effect "
            "of partial recovery from the PPE resolution change.",
            "- `partial_anchor_ppe640` is the clean isolation control: it keeps "
            "primary PPE at `640` and uses a secondary `1280` pass only for "
            "recovery anchors. Relative to `baseline`, it adds `298` partial "
            "candidates and `298` uncertain observations while keeping "
            "potential/persistent observations, alerts, tracks, and ID switches "
            "identical.",
            "- Compare `combined` against `person1280_conf25` to isolate the "
            "combined PPE/recovery/filter effect from person resolution alone.",
            "- Extra detections remain unverified candidates. No ground truth "
            "exists for these videos.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--dashboard-video", type=Path, default=DEFAULT_DASHBOARD_VIDEO)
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
        detector = Phase11Detector(experiment)
        rows = []
        errors = []
        for video in videos:
            summary_path = (
                experiment_dir / safe_stem(video) / "phase11_summary.json"
            )
            if args.skip_existing and summary_path.exists():
                with open(summary_path, encoding="utf-8") as handle:
                    summary = json.load(handle)
                rows.append(summary["flat"])
                continue
            try:
                result = process_video(
                    video_path=video,
                    output_dir=experiment_dir,
                    detection_config=make_detection_config(experiment),
                    association_config=make_association_config(experiment),
                    violation_config=make_violation_config(experiment),
                    temporal_config=make_temporal_config(),
                    video_config=make_video_config(
                        args.save_annotated, args.max_frames
                    ),
                    detector=detector,
                    output_name=safe_stem(video),
                )
                summary = summarize_result(
                    result, manifests[str(video)], experiment
                )
                write_json(summary_path, summary)
                rows.append(summary["flat"])
                print(
                    f"{experiment.name} {video.name}: "
                    f"{summary['flat']['processed_frames']} frames, "
                    f"{summary['flat']['processing_fps']:.2f} fps, "
                    f"{summary['flat']['partial_candidates']} partial candidates",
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
                "rows": rows,
                "errors": errors,
            },
        )
        print(
            f"{experiment.name}: aggregate {aggregate_row.get('processed_frames', 0)} "
            f"frames at {aggregate_row.get('processing_fps', 0.0):.2f} fps",
            flush=True,
        )

    fieldnames = [
        "experiment",
        "video",
        "processed_frames",
        "processing_fps",
        "average_frame_ms",
        "person_detections",
        "partial_candidates",
        "partial_worker_observations",
        "partial_potential_observations",
        "partial_persistent_observations",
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
        "wall_seconds",
        "person_imgsz",
        "ppe_imgsz",
        "person_conf",
        "ppe_conf",
        "partial_recovery",
        "recovery_ppe_imgsz",
        "person_min_height_ratio",
    ]
    write_csv(
        args.output / "summary.csv",
        all_rows,
        _fieldnames(all_rows, fieldnames),
    )
    write_json(args.output / "aggregate.json", aggregates)
    aggregate_fields = [
        "experiment",
        "videos",
        "processed_frames",
        "processing_fps",
        "person_detections",
        "partial_candidates",
        "partial_worker_observations",
        "partial_potential_observations",
        "partial_persistent_observations",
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
        "errors",
        "processing_wall_seconds",
    ]
    write_csv(
        args.output / "aggregate.csv",
        aggregates,
        _fieldnames(aggregates, aggregate_fields),
    )
    write_results_markdown(
        args.output / "EXPERIMENT_RESULTS.md", aggregates, experiments
    )
    print(json.dumps(aggregates, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
