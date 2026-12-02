"""Render Phase 11 frame-332 and partial-candidate visual comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase8_independent_testing import find_videos, safe_stem

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "phase11_generalization"
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "datasets" / "independent_testing"
DEFAULT_DASHBOARD_VIDEO = (
    PROJECT_ROOT
    / "outputs"
    / "dashboard"
    / "uploads"
    / "571c68804763"
    / "videoplayback.mp4"
)
EXPERIMENTS = (
    "baseline",
    "ppe1280",
    "partial_anchor",
    "partial_anchor_ppe640",
    "person1280_conf25",
    "combined",
)
STATUS_COLORS = {
    "COMPLIANT": (60, 190, 60),
    "POTENTIAL_MISSING_HELMET": (40, 150, 240),
    "POTENTIAL_MISSING_VEST": (40, 150, 240),
    "POTENTIAL_MISSING_BOTH": (40, 40, 230),
    "UNCERTAIN": (180, 180, 180),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--dashboard-video", type=Path, default=DEFAULT_DASHBOARD_VIDEO)
    parser.add_argument("--frame", type=int, default=332)
    return parser.parse_args()


def load_result(output: Path, experiment: str, stem: str) -> dict:
    path = output / "experiments" / experiment / stem / "video_results.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def find_frame(result: dict, frame_index: int) -> dict:
    for frame in result.get("frames", []):
        if int(frame.get("frame_index", -1)) == frame_index:
            return frame
    return {}


def draw_frame(frame, frame_data: dict, caption: str):
    canvas = frame.copy()
    for worker in frame_data.get("workers", []):
        bbox = worker.get("person_bbox")
        if not bbox:
            continue
        color = STATUS_COLORS.get(worker.get("overall_status"), (200, 200, 200))
        thickness = 2 if worker.get("partial_candidate") else 1
        x1, y1, x2, y2 = [int(round(value)) for value in bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = worker.get("worker_id", "")
        if worker.get("partial_candidate"):
            label += " partial"
        label += f" {worker.get('overall_status', '')}"
        cv2.putText(
            canvas,
            label,
            (max(0, x1), max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            color,
            1,
            cv2.LINE_AA,
        )
    return add_caption(canvas, caption)


def add_caption(image, text: str, bar: int = 28):
    canvas = cv2.copyMakeBorder(
        image,
        bar,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    cv2.putText(
        canvas,
        text,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def read_frame(video: Path, frame_index: int):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    capture.release()
    return frame if ok else None


def sample_indices(items: list[int], limit: int) -> list[int]:
    if len(items) <= limit:
        return items
    positions = np.linspace(0, len(items) - 1, limit)
    return [items[int(round(position))] for position in positions]


def crop_cell(frame, box, label: str, size: int = 180):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    pad_x = max(20.0, box_width * 0.75)
    pad_y = max(20.0, box_height * 0.75)
    left = max(0, int(round(x1 - pad_x)))
    top = max(0, int(round(y1 - pad_y)))
    right = min(width, int(round(x2 + pad_x)))
    bottom = min(height, int(round(y2 + pad_y)))
    crop = frame[top:bottom, left:right].copy()
    if crop.size == 0:
        return None
    local_x1 = int(round(x1)) - left
    local_y1 = int(round(y1)) - top
    local_x2 = int(round(x2)) - left
    local_y2 = int(round(y2)) - top
    cv2.rectangle(
        crop,
        (local_x1, local_y1),
        (local_x2, local_y2),
        (230, 80, 230),
        2,
    )
    scale = min(size / crop.shape[1], size / crop.shape[0])
    resized = cv2.resize(
        crop,
        (
            max(1, int(round(crop.shape[1] * scale))),
            max(1, int(round(crop.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_CUBIC,
    )
    cell = np.full((size + 22, size, 3), 20, dtype=np.uint8)
    offset_x = (size - resized.shape[1]) // 2
    offset_y = (size - resized.shape[0]) // 2
    cell[offset_y : offset_y + resized.shape[0], offset_x : offset_x + resized.shape[1]] = resized
    cv2.putText(
        cell,
        label,
        (4, size + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return cell


def make_contact_sheet(cells: list, path: Path, columns: int = 5) -> None:
    if not cells:
        return
    rows = []
    for start in range(0, len(cells), columns):
        row = cells[start : start + columns]
        while len(row) < columns:
            row.append(np.full_like(cells[0], 20))
        rows.append(cv2.hconcat(row))
    sheet = cv2.vconcat(rows)
    cv2.imwrite(str(path), sheet)


def collect_partial_samples(
    output: Path,
    experiment: str,
    videos: list[Path],
    per_video: int = 6,
) -> list[dict]:
    samples = []
    for video in videos:
        result = load_result(output, experiment, safe_stem(video))
        if not result:
            continue
        frames = []
        for frame in result.get("frames", []):
            partials = [
                person
                for person in frame.get("persons", [])
                if person.get("partial_candidate")
            ]
            if partials:
                frames.append((int(frame["frame_index"]), partials))
        selected = sample_indices([item[0] for item in frames], per_video)
        by_index = {item[0]: item[1] for item in frames}
        for frame_index in selected:
            samples.append(
                {
                    "video": video,
                    "frame_index": frame_index,
                    "partials": by_index[frame_index],
                }
            )
    return samples


def main() -> int:
    args = parse_args()
    visual_dir = args.output / "VISUAL_COMPARISONS"
    visual_dir.mkdir(parents=True, exist_ok=True)
    videos = find_videos(args.video_dir)
    if args.dashboard_video.exists():
        videos.append(args.dashboard_video)
    frame = read_frame(args.dashboard_video, args.frame)
    if frame is None:
        raise SystemExit("Could not read the dashboard frame")

    index_rows = []
    rendered = {}
    for experiment in EXPERIMENTS:
        result = load_result(args.output, experiment, safe_stem(args.dashboard_video))
        if not result:
            continue
        frame_data = find_frame(result, args.frame)
        caption = (
            f"{experiment} | frame {args.frame} | "
            f"workers={len(frame_data.get('workers', []))} | "
            f"partial={sum(1 for person in frame_data.get('persons', []) if person.get('partial_candidate'))}"
        )
        image = draw_frame(frame, frame_data, caption)
        path = visual_dir / f"frame{args.frame:03d}_{experiment}.png"
        cv2.imwrite(str(path), image)
        rendered[experiment] = image
        index_rows.append(
            {
                "experiment": experiment,
                "video": args.dashboard_video.name,
                "frame_index": args.frame,
                "workers": len(frame_data.get("workers", [])),
                "partial_candidates": sum(
                    1
                    for person in frame_data.get("persons", [])
                    if person.get("partial_candidate")
                ),
                "image": str(path),
            }
        )

    if "baseline" in rendered and "combined" in rendered:
        comparison = cv2.hconcat([rendered["baseline"], rendered["combined"]])
        path = visual_dir / f"frame{args.frame:03d}_baseline_vs_combined.png"
        cv2.imwrite(str(path), comparison)
    if "baseline" in rendered and "partial_anchor_ppe640" in rendered:
        comparison = cv2.hconcat(
            [rendered["baseline"], rendered["partial_anchor_ppe640"]]
        )
        path = (
            visual_dir
            / f"frame{args.frame:03d}_baseline_vs_partial_anchor_ppe640.png"
        )
        cv2.imwrite(str(path), comparison)
    if "ppe1280" in rendered and "partial_anchor" in rendered:
        comparison = cv2.hconcat(
            [rendered["ppe1280"], rendered["partial_anchor"]]
        )
        path = visual_dir / f"frame{args.frame:03d}_ppe1280_vs_partial_anchor.png"
        cv2.imwrite(str(path), comparison)
    if "person1280_conf25" in rendered and "combined" in rendered:
        comparison = cv2.hconcat(
            [rendered["person1280_conf25"], rendered["combined"]]
        )
        path = visual_dir / f"frame{args.frame:03d}_person1280_vs_combined.png"
        cv2.imwrite(str(path), comparison)

    crop_names = (
        "baseline",
        "partial_anchor",
        "partial_anchor_ppe640",
        "combined",
    )
    if all(name in rendered for name in crop_names):
        cells = []
        for name in crop_names:
            image = rendered[name]
            crop = image[178:288, 90:250]
            enlarged = cv2.resize(
                crop,
                (crop.shape[1] * 4, crop.shape[0] * 4),
                interpolation=cv2.INTER_CUBIC,
            )
            cells.append(add_caption(enlarged, name, bar=24))
        path = visual_dir / f"frame{args.frame:03d}_left_worker_comparison.png"
        cv2.imwrite(str(path), cv2.hconcat(cells))

    for experiment in ("partial_anchor", "partial_anchor_ppe640", "combined"):
        samples = collect_partial_samples(
            args.output, experiment, videos, per_video=6
        )
        cells = []
        for sample in samples:
            video = sample["video"]
            frame_index = sample["frame_index"]
            image = read_frame(video, frame_index)
            if image is None:
                continue
            for person in sample["partials"]:
                label = f"{safe_stem(video)} f{frame_index}"
                cell = crop_cell(image, person["bbox"], label)
                if cell is not None:
                    cells.append(cell)
        make_contact_sheet(
            cells,
            visual_dir / f"partial_candidates_{experiment}.png",
        )

    with open(visual_dir / "index.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment",
                "video",
                "frame_index",
                "workers",
                "partial_candidates",
                "image",
            ],
        )
        writer.writeheader()
        writer.writerows(index_rows)
    print(json.dumps({"visual_dir": str(visual_dir), "rows": index_rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
