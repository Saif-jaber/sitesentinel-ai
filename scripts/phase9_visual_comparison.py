"""Build label-free visual comparisons for Phase 9 experiments."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase8_independent_testing import find_videos, safe_stem, write_csv

DEFAULT_ROOT = PROJECT_ROOT / "outputs" / "phase9_robustness"
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "datasets" / "independent_testing"

COLORS = {
    "person": (42, 214, 92),
    "helmet": (58, 58, 220),
    "head": (32, 156, 245),
    "vest": (245, 150, 32),
}

CANDIDATES = {
    "tile640": ["vid2", "vid1", "vid3"],
    "person1280": ["vid2", "vid3"],
    "person960": ["vid2"],
    "ppe_crop": ["vid_4", "vid3", "vid1"],
    "ppe960": ["vid_4", "vid3"],
    "clahe": ["vid2", "vid1"],
    "botsort": ["vid_4", "vid3"],
}


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def frames_by_index(path: Path) -> dict[int, dict]:
    return {
        int(row["frame_index"]): row
        for row in read_csv_rows(path)
    }


def detections_by_frame(path: Path) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in read_csv_rows(path):
        grouped[int(row["frame_index"])].append(row)
    return grouped


def frame_counts(rows: list[dict]) -> dict[str, int]:
    counts = {
        "person": 0,
        "helmet": 0,
        "head": 0,
        "vest": 0,
        "assigned": 0,
    }
    for row in rows:
        name = str(row.get("class_name", ""))
        if name in counts:
            counts[name] += 1
        if row.get("assigned_worker_id"):
            counts["assigned"] += 1
    return counts


def alert_started(frame: dict | None) -> bool:
    if not frame:
        return False
    return str(frame.get("alert_started", "")).lower() in {"true", "1", "yes"}


def score_frame(
    experiment: str,
    baseline_detections: list[dict],
    candidate_detections: list[dict],
    candidate_frame: dict | None,
    baseline_frame: dict | None,
) -> tuple[int, dict]:
    baseline = frame_counts(baseline_detections)
    candidate = frame_counts(candidate_detections)
    extra_person = candidate["person"] - baseline["person"]
    extra_ppe = (
        candidate["helmet"]
        + candidate["head"]
        + candidate["vest"]
        - baseline["helmet"]
        - baseline["head"]
        - baseline["vest"]
    )
    extra_assigned = candidate["assigned"] - baseline["assigned"]
    alerts = int(alert_started(candidate_frame)) - int(
        alert_started(baseline_frame)
    )
    if experiment in {"tile640", "person1280", "person960"}:
        score = extra_person + 2 * extra_assigned + 2 * alerts
    elif experiment == "clahe":
        score = 2 * alerts + extra_person
    elif experiment == "botsort":
        score = 2 * alerts + extra_person
    else:
        score = 3 * extra_assigned + extra_ppe + 3 * alerts
    return score, {
        "baseline": baseline,
        "candidate": candidate,
        "extra_person": extra_person,
        "extra_ppe": extra_ppe,
        "extra_assigned": extra_assigned,
        "alert_delta": alerts,
    }


def select_frames(
    baseline_frames: dict[int, dict],
    baseline_detections: dict[int, list[dict]],
    candidate_frames: dict[int, dict],
    candidate_detections: dict[int, list[dict]],
    experiment: str,
    limit: int,
    minimum_gap: int = 20,
) -> list[dict]:
    scored = []
    for frame_index in sorted(
        set(baseline_detections) | set(candidate_detections)
    ):
        score, detail = score_frame(
            experiment,
            baseline_detections.get(frame_index, []),
            candidate_detections.get(frame_index, []),
            candidate_frames.get(frame_index),
            baseline_frames.get(frame_index),
        )
        if score <= 0:
            continue
        scored.append(
            {
                "frame_index": frame_index,
                "score": score,
                **detail,
            }
        )
    scored.sort(key=lambda item: (-item["score"], item["frame_index"]))
    selected = []
    for item in scored:
        if any(
            abs(item["frame_index"] - other["frame_index"]) < minimum_gap
            for other in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= limit:
            break
    return sorted(selected, key=lambda item: item["frame_index"])


def load_frame(video: Path, frame_index: int):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
    ok, frame = capture.read()
    capture.release()
    return frame if ok else None


def draw_detections(frame, rows: list[dict]):
    canvas = frame.copy()
    for row in rows:
        x1 = int(round(float(row.get("x1", 0))))
        y1 = int(round(float(row.get("y1", 0))))
        x2 = int(round(float(row.get("x2", 0))))
        y2 = int(round(float(row.get("y2", 0))))
        class_name = str(row.get("class_name", ""))
        color = COLORS.get(class_name, (220, 220, 220))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        track_id = row.get("track_id")
        worker_id = row.get("assigned_worker_id")
        parts = [class_name, f"{float(row.get('confidence', 0.0)):.2f}"]
        if track_id:
            parts.append(f"T{track_id}")
        if worker_id:
            parts.append(str(worker_id))
        label = " ".join(parts)
        (width, height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            1,
        )
        cv2.rectangle(
            canvas,
            (x1, max(0, y1 - height - 6)),
            (x1 + width + 6, y1),
            (15, 15, 15),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 3, max(10, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return canvas


def add_caption(frame, text: str, height: int = 42):
    canvas = cv2.copyMakeBorder(
        frame,
        height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(18, 18, 18),
    )
    cv2.putText(
        canvas,
        text,
        (8, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def side_by_side(
    baseline_frame,
    baseline_detections: list[dict],
    candidate_frame,
    candidate_detections: list[dict],
    baseline_text: str,
    candidate_text: str,
):
    left = add_caption(
        draw_detections(baseline_frame, baseline_detections),
        baseline_text,
    )
    right = add_caption(
        draw_detections(candidate_frame, candidate_detections),
        candidate_text,
    )
    height = min(left.shape[0], right.shape[0])
    left = left[:height]
    right = right[:height]
    return cv2.hconcat([left, right])


def make_sheet(images: list[Image.Image], path: Path, columns: int = 1):
    if not images:
        return
    margin = 10
    width = max(image.width for image in images)
    heights = [image.height for image in images]
    rows = (len(images) + columns - 1) // columns
    row_heights = [
        max(heights[row * columns : (row + 1) * columns])
        for row in range(rows)
    ]
    canvas = Image.new(
        "RGB",
        (
            columns * width + (columns + 1) * margin,
            sum(row_heights) + (rows + 1) * margin,
        ),
        (12, 12, 12),
    )
    for index, image in enumerate(images):
        column = index % columns
        row = index // columns
        x = margin + column * (width + margin)
        y = margin + sum(row_heights[:row]) + row * margin
        canvas.paste(image, (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def parse_candidates(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(CANDIDATES)
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [name for name in names if name not in CANDIDATES]
    if unknown:
        raise ValueError(
            f"Unknown candidates: {', '.join(unknown)}. "
            f"Available: {', '.join(CANDIDATES)}"
        )
    return names


def run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    videos = {
        safe_stem(video): video
        for video in find_videos(args.video_dir)
    }
    output_dir = root / "VISUAL_COMPARISONS"
    output_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    all_images: list[Image.Image] = []

    for experiment in parse_candidates(args.candidates):
        for video_key in CANDIDATES[experiment]:
            if video_key not in videos:
                print(f"Skipping missing video: {video_key}", file=sys.stderr)
                continue
            baseline_dir = root / "experiments" / "baseline" / "videos" / video_key
            candidate_dir = root / "experiments" / experiment / "videos" / video_key
            baseline_frames = frames_by_index(baseline_dir / "frames.csv")
            candidate_frames = frames_by_index(candidate_dir / "frames.csv")
            baseline_detections = detections_by_frame(
                baseline_dir / "detections.csv"
            )
            candidate_detections = detections_by_frame(
                candidate_dir / "detections.csv"
            )
            selected = select_frames(
                baseline_frames,
                baseline_detections,
                candidate_frames,
                candidate_detections,
                experiment,
                limit=args.limit,
                minimum_gap=args.minimum_gap,
            )
            if not selected:
                print(
                    f"No positive difference frames for {experiment}/{video_key}",
                    file=sys.stderr,
                )
                continue
            experiment_dir = output_dir / f"{video_key}_{experiment}"
            experiment_dir.mkdir(parents=True, exist_ok=True)
            images = []
            for item in selected:
                frame_index = int(item["frame_index"])
                frame = load_frame(videos[video_key], frame_index)
                if frame is None:
                    continue
                frame_info = candidate_frames.get(frame_index, {})
                timestamp = float(frame_info.get("timestamp_seconds", 0.0))
                baseline_counts = item["baseline"]
                candidate_counts = item["candidate"]
                baseline_text = (
                    f"baseline | f{frame_index} | t{timestamp:.2f}s | "
                    f"persons {baseline_counts['person']} | "
                    f"PPE {baseline_counts['helmet'] + baseline_counts['head'] + baseline_counts['vest']} | "
                    f"assigned {baseline_counts['assigned']}"
                )
                candidate_text = (
                    f"{experiment} | f{frame_index} | t{timestamp:.2f}s | "
                    f"persons {candidate_counts['person']} | "
                    f"PPE {candidate_counts['helmet'] + candidate_counts['head'] + candidate_counts['vest']} | "
                    f"assigned {candidate_counts['assigned']}"
                )
                comparison = side_by_side(
                    frame,
                    baseline_detections.get(frame_index, []),
                    frame,
                    candidate_detections.get(frame_index, []),
                    baseline_text,
                    candidate_text,
                )
                filename = f"f{frame_index:06d}_t{timestamp:07.2f}s.jpg"
                destination = experiment_dir / filename
                cv2.imwrite(
                    str(destination),
                    comparison,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                )
                image = Image.fromarray(
                    cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)
                )
                images.append(image)
                all_images.append(image)
                index_rows.append(
                    {
                        "experiment": experiment,
                        "video": videos[video_key].name,
                        "frame_index": frame_index,
                        "timestamp_seconds": round(timestamp, 6),
                        "score": item["score"],
                        "baseline_persons": baseline_counts["person"],
                        "candidate_persons": candidate_counts["person"],
                        "baseline_assigned": baseline_counts["assigned"],
                        "candidate_assigned": candidate_counts["assigned"],
                        "baseline_alert": int(
                            alert_started(baseline_frames.get(frame_index))
                        ),
                        "candidate_alert": int(
                            alert_started(candidate_frames.get(frame_index))
                        ),
                        "image_path": str(destination),
                    }
                )
            if images:
                make_sheet(
                    images,
                    experiment_dir / "comparison_sheet.jpg",
                    columns=1,
                )

    write_csv(output_dir / "index.csv", index_rows)
    make_sheet(
        all_images,
        output_dir / "all_comparisons_sheet.jpg",
        columns=1,
    )
    readme = [
        "# Phase 9 Visual Comparisons",
        "",
        "Each image shows baseline on the left and one experiment on the right "
        "for the same source frame.",
        "",
        "Colors: person green, helmet red, head orange, vest blue.",
        "",
        "These frames were selected by label-independent deltas such as extra "
        "person detections, extra assigned PPE, or an alert start. They are "
        "review targets, not confirmed true positives.",
        "",
        "| Experiment | Video | Frame | Time | Baseline persons | Candidate persons | Baseline assigned | Candidate assigned | Image |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in index_rows:
        readme.append(
            f"| {row['experiment']} | {row['video']} | {row['frame_index']} | "
            f"{row['timestamp_seconds']:.2f}s | {row['baseline_persons']} | "
            f"{row['candidate_persons']} | {row['baseline_assigned']} | "
            f"{row['candidate_assigned']} | `{Path(row['image_path']).name}` |"
        )
    (output_dir / "README.md").write_text(
        "\n".join(readme) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(index_rows)} comparisons to {output_dir}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create side-by-side Phase 9 visual comparisons."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=DEFAULT_VIDEO_DIR,
    )
    parser.add_argument(
        "--candidates",
        default="tile640,person1280,ppe_crop,ppe960,clahe,botsort",
        help="Comma-separated candidates or 'all'.",
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--minimum-gap", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
