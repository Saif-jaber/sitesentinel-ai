"""Create clearly labeled simulated videos from validation images.

These are not real video recordings. They add deterministic camera pan, zoom,
and a synthetic occluder to a few validation stills so that tracker continuity,
entry/exit, and occlusion behavior can be exercised without downloading videos
or changing the dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "datasets" / "ppe" / "val" / "images"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "phase6_video_tracking" / "test_inputs"
)


def _load(source_dir: Path, name: str) -> np.ndarray:
    path = source_dir / name
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read validation image: {path}")
    return image


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (20, 20, 20), -1)
    cv2.putText(
        out,
        text,
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return out


def _writer(path: Path, fps: float, width: int, height: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {path}")
    return writer


def make_single_worker(source_dir: Path, output_dir: Path) -> Path:
    image = _load(source_dir, "ds1_hard_hat_workers1046.png")
    image = cv2.resize(image, (560, 560), interpolation=cv2.INTER_CUBIC)
    width = height = 448
    path = output_dir / "sim_single_worker.mp4"
    writer = _writer(path, 12.0, width, height)
    frames = 36
    for index in range(frames):
        phase = index / max(1, frames - 1)
        x = int(round(18 + 72 * (0.5 - 0.5 * np.cos(2 * np.pi * phase))))
        y = int(round(30 + 24 * (0.5 - 0.5 * np.cos(2 * np.pi * phase))))
        crop = image[y:y + height, x:x + width]
        writer.write(
            _label(
                crop,
                "SIMULATED camera pan from validation image - not real video",
            )
        )
    writer.release()
    return path


def make_multiple_workers(source_dir: Path, output_dir: Path) -> Path:
    image = _load(source_dir, "ds1_hard_hat_workers3671.png")
    image = cv2.resize(image, (800, 800), interpolation=cv2.INTER_CUBIC)
    width = height = 480
    path = output_dir / "sim_multiple_workers.mp4"
    writer = _writer(path, 12.0, width, height)
    frames = 48
    for index in range(frames):
        phase = index / max(1, frames - 1)
        x = int(round(10 + 300 * phase))
        y = int(round(80 + 40 * np.sin(2 * np.pi * phase)))
        crop = image[y:y + height, x:x + width]
        writer.write(
            _label(
                crop,
                "SIMULATED horizontal camera pan - workers enter and leave frame",
            )
        )
    writer.release()
    return path


def make_occlusion(source_dir: Path, output_dir: Path) -> Path:
    image = _load(source_dir, "ds1_hard_hat_workers1046.png")
    image = cv2.resize(image, (560, 560), interpolation=cv2.INTER_CUBIC)
    width = height = 448
    path = output_dir / "sim_occlusion.mp4"
    writer = _writer(path, 12.0, width, height)
    frames = 40
    for index in range(frames):
        phase = index / max(1, frames - 1)
        x = int(round(18 + 72 * (0.5 - 0.5 * np.cos(2 * np.pi * phase))))
        y = int(round(30 + 24 * (0.5 - 0.5 * np.cos(2 * np.pi * phase))))
        frame = image[y:y + height, x:x + width].copy()
        if 12 <= index <= 22:
            bar_x = int(round(140 + 160 * (index - 12) / 10))
            cv2.rectangle(
                frame,
                (bar_x, 0),
                (bar_x + 110, height - 1),
                (85, 85, 85),
                -1,
            )
            cv2.putText(
                frame,
                "synthetic occluder",
                (max(2, bar_x + 4), height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        writer.write(
            _label(
                frame,
                "SIMULATED occlusion over validation image - not real video",
            )
        )
    writer.release()
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create simulated Phase 6 test videos from validation images."
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        make_single_worker(args.source_dir, args.output_dir),
        make_multiple_workers(args.source_dir, args.output_dir),
        make_occlusion(args.source_dir, args.output_dir),
    ]
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
