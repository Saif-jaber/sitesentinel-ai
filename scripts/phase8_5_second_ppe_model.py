"""Train and optionally evaluate a second PPE detector under the baseline protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATA = PROJECT_ROOT / "datasets" / "ppe" / "data.yaml"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "site_sentinel"
DEFAULT_NAME = "yolo11n_ppe"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "outputs" / "phase8_5_robustness" / "second_ppe"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle, skipinitialspace=True)]


def build_protocol(args: argparse.Namespace, run_dir: Path) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Second PPE architecture comparison under the frozen baseline protocol.",
        "model": str(args.model),
        "data": str(args.data.resolve()),
        "run_dir": str(run_dir),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": str(args.device),
        "workers": args.workers,
        "seed": args.seed,
        "optimizer": "AdamW",
        "lr0": 0.001429,
        "lrf": 0.01,
        "warmup_epochs": 3.0,
        "close_mosaic": 2,
        "deterministic": True,
        "amp": True,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "note": "The Phase 7 test split is used only for final comparison, never for model selection or threshold tuning.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a second PPE detector and optionally run Phase 7 evaluation."
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    run_dir = args.project / args.name
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = build_protocol(args, run_dir)
    (output / "training_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    if run_dir.exists() and not args.exist_ok:
        print(
            f"Run directory already exists: {run_dir}. "
            "Use --exist-ok to overwrite or choose a new --name.",
            file=sys.stderr,
        )
        return 2

    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001429,
        lrf=0.01,
        warmup_epochs=3.0,
        close_mosaic=2,
        amp=True,
        project=str(args.project),
        name=args.name,
        exist_ok=args.exist_ok,
        verbose=True,
    )

    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    results = read_results(run_dir / "results.csv")
    metadata = {
        **protocol,
        "best": str(best),
        "last": str(last),
        "best_sha256": sha256(best) if best.is_file() else None,
        "last_sha256": sha256(last) if last.is_file() else None,
        "epochs_completed": len(results),
        "final_metrics": results[-1] if results else {},
        "final_val": {
            "precision": results[-1].get("metrics/precision(B)")
            if results
            else None,
            "recall": results[-1].get("metrics/recall(B)")
            if results
            else None,
            "map50": results[-1].get("metrics/mAP50(B)")
            if results
            else None,
            "map50_95": results[-1].get("metrics/mAP50-95(B)")
            if results
            else None,
        },
    }
    (output / "training_summary.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best weights: {best}", flush=True)
    print(f"Training summary: {output / 'training_summary.json'}", flush=True)

    if args.evaluate:
        evaluation_dir = output / "phase7_evaluation"
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "phase7_evaluation.py"),
            "--model",
            str(best),
            "--output",
            str(evaluation_dir),
        ]
        print("Running Phase 7 comparison evaluation...", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            print(
                f"Phase 7 evaluation failed with exit code {completed.returncode}",
                file=sys.stderr,
            )
            return completed.returncode
        print(f"Evaluation output: {evaluation_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
