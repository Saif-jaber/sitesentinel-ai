"""SiteSentinel AI - Phase 2 baseline training for YOLOv8n on the PPE dataset.

This script trains a 3-class detector (helmet, head, vest) from COCO-pretrained
YOLOv8n weights. It never uses the test split. Run it from anywhere; all paths
are resolved relative to this file.

Baseline command:
    .\\.venv\\Scripts\\python.exe train.py

Pre-flight check without training:
    .\\.venv\\Scripts\\python.exe train.py --check-only
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "datasets" / "ppe" / "data.yaml"
EXPECTED_CLASSES = {0: "helmet", 1: "head", 2: "vest"}

DEFAULT_CONFIG = {
    "model": "yolov8n.pt",
    "epochs": 10,
    "imgsz": 640,
    "batch": 8,
    "device": 0,
    "workers": 4,
    "patience": 10,
    "seed": 42,
    "deterministic": True,
    "amp": True,
    "pretrained": True,
    "plots": True,
    "save": True,
    "val": True,
    "exist_ok": False,
    "close_mosaic": 2,
    "optimizer": "auto",
    "verbose": True,
    "project": "runs/site_sentinel",
    "name": "yolov8n_ppe",
}


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def verify_environment(device: int) -> dict:
    log(f"PyTorch {torch.__version__} | Ultralytics import OK | Python {platform.python_version()}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Training was stopped before it started. "
            "Install a CUDA-enabled PyTorch build or use --device cpu."
        )
    device_count = torch.cuda.device_count()
    if device < 0 or device >= device_count:
        raise RuntimeError(
            f"Requested CUDA device {device}, but only {device_count} device(s) are visible."
        )
    gpu_name = torch.cuda.get_device_name(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_gb = free_bytes / 1024 ** 3
    total_gb = total_bytes / 1024 ** 3
    log(f"CUDA device {device}: {gpu_name}")
    log(f"VRAM: {free_gb:.2f} GB free / {total_gb:.2f} GB total")
    if free_gb < 2.0:
        log("WARNING: less than 2 GB VRAM free; batch=8 may fail. Close other GPU apps.")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": True,
        "gpu_name": gpu_name,
        "vram_free_gb": round(free_gb, 2),
        "vram_total_gb": round(total_gb, 2),
    }


def verify_dataset() -> dict:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {DATA_YAML}")
    with open(DATA_YAML, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    names = data.get("names", {})
    if isinstance(names, list):
        names = {index: value for index, value in enumerate(names)}
    normalized = {int(key): str(value) for key, value in names.items()}
    if normalized != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected class mapping in {DATA_YAML}: {normalized}. "
            f"Expected {EXPECTED_CLASSES}."
        )

    root = Path(str(data.get("path", "")))
    split_info = {}
    for split in ("train", "val", "test"):
        entry = data.get(split)
        if not entry:
            raise ValueError(f"Split '{split}' is missing from {DATA_YAML}")
        images_dir = (root / str(entry)).resolve()
        labels_dir = images_dir.parent / "labels"
        if not images_dir.is_dir():
            raise FileNotFoundError(f"{split} images directory not found: {images_dir}")
        split_info[split] = {
            "images_dir": str(images_dir),
            "images": sum(1 for _ in images_dir.glob("*") if _.is_file()),
            "labels_dir_exists": labels_dir.is_dir(),
        }

    log(f"Dataset YAML: {DATA_YAML}")
    for split, info in split_info.items():
        log(f"  {split}: {info['images']:,} images -> {info['images_dir']}")
    log("Class mapping verified: 0=helmet, 1=head, 2=vest")
    log("Test split will NOT be used for training, tuning, or model selection.")
    return {
        "yaml": str(DATA_YAML),
        "root": str(root),
        "classes": {str(k): v for k, v in normalized.items()},
        "splits": split_info,
    }


def build_config(args: argparse.Namespace) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update({
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "name": args.name,
        "seed": args.seed,
    })
    return config


def run_dir_for(config: dict) -> Path:
    return PROJECT_ROOT / config["project"] / config["name"]


def prepare_output_dir(config: dict, overwrite: bool) -> Path:
    run_dir = run_dir_for(config)
    if run_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {run_dir}\n"
            "Refusing to overwrite previous results. Use a new --name or pass "
            "--overwrite only after inspecting the existing run."
        )
    if run_dir.exists() and overwrite:
        log(f"WARNING: --overwrite set; existing run directory will be reused: {run_dir}")
    return run_dir


def save_metadata(run_dir: Path, config: dict, environment: dict,
                  dataset: dict, duration_s: float, metrics: dict,
                  outputs: dict) -> Path:
    metadata = {
        "project": "SiteSentinel AI",
        "phase": "2 - baseline training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(duration_s, 2),
        "duration_human": f"{duration_s / 60:.2f} min",
        "config": config,
        "environment": environment,
        "dataset": dataset,
        "final_validation_metrics": metrics,
        "output_files_present": outputs,
        "notes": [
            "Trained only on the train split; validated on the val split.",
            "The test split was not used for training, tuning, or model selection.",
            "close_mosaic=2 keeps mosaic augmentation enabled for the first 8 of 10 epochs.",
            "patience=10 matches epochs so the full 10-epoch baseline completes.",
        ],
    }
    path = run_dir / "training_metadata.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return path


def check_outputs(run_dir: Path) -> dict:
    expected = [
        "weights/best.pt",
        "weights/last.pt",
        "results.csv",
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "P_curve.png",
        "R_curve.png",
        "F1_curve.png",
    ]
    return {name: (run_dir / name).is_file() for name in expected}


def print_metrics(metrics: dict) -> None:
    if not metrics:
        log("No aggregate validation metrics were returned by the trainer.")
        return
    pretty = {
        "precision": metrics.get("metrics/precision(B)"),
        "recall": metrics.get("metrics/recall(B)"),
        "mAP50": metrics.get("metrics/mAP50(B)"),
        "mAP50-95": metrics.get("metrics/mAP50-95(B)"),
    }
    for key, value in pretty.items():
        if value is None:
            continue
        log(f"  val {key}: {float(value):.4f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiteSentinel AI YOLOv8n baseline training")
    parser.add_argument("--model", default=DEFAULT_CONFIG["model"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--imgsz", type=int, default=DEFAULT_CONFIG["imgsz"])
    parser.add_argument("--batch", type=int, default=DEFAULT_CONFIG["batch"])
    parser.add_argument("--device", type=int, default=DEFAULT_CONFIG["device"])
    parser.add_argument("--workers", type=int, default=DEFAULT_CONFIG["workers"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--name", default=DEFAULT_CONFIG["name"])
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Reuse an existing run directory (only after inspecting it).",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="Verify environment, dataset and configuration, then exit without training.",
    )
    args = parser.parse_args(argv)

    config = build_config(args)
    log("=" * 68)
    log("SITESENTINEL AI - PHASE 2 BASELINE TRAINING")
    log("=" * 68)
    log(f"Project root: {PROJECT_ROOT}")
    log("Configuration:")
    for key, value in config.items():
        log(f"  {key}: {value}")

    try:
        environment = verify_environment(config["device"])
        dataset = verify_dataset()
        run_dir = prepare_output_dir(config, args.overwrite)
        log(f"Output directory: {run_dir}")

        if args.check_only:
            log("Check-only mode: no training started.")
            log("Pre-flight checks passed.")
            return 0

        log("Loading pretrained weights...")
        model = YOLO(config["model"])
        log(f"Model task: {model.task}")

        train_kwargs = {
            "data": str(DATA_YAML),
            "epochs": config["epochs"],
            "imgsz": config["imgsz"],
            "batch": config["batch"],
            "device": config["device"],
            "workers": config["workers"],
            "patience": config["patience"],
            "seed": config["seed"],
            "deterministic": config["deterministic"],
            "amp": config["amp"],
            "pretrained": config["pretrained"],
            "plots": config["plots"],
            "save": config["save"],
            "val": config["val"],
            "close_mosaic": config["close_mosaic"],
            "optimizer": config["optimizer"],
            "verbose": config["verbose"],
            "project": str(PROJECT_ROOT / config["project"]),
            "name": config["name"],
            "exist_ok": bool(config["exist_ok"] or args.overwrite),
        }

        log("Starting training. This may take several minutes on the RTX 4070.")
        started = time.perf_counter()
        model.train(**train_kwargs)
        duration = time.perf_counter() - started

        trainer = getattr(model, "trainer", None)
        actual_run_dir = Path(getattr(trainer, "save_dir", run_dir))
        metrics = dict(getattr(trainer, "metrics", {}) or {})
        outputs = check_outputs(actual_run_dir)
        metadata_path = save_metadata(
            actual_run_dir, config, environment, dataset, duration, metrics, outputs
        )

        log("-" * 68)
        log(f"Training finished in {duration / 60:.2f} minutes ({duration:.1f} s).")
        log("Final validation metrics (val split):")
        print_metrics(metrics)
        log(f"Best weights: {actual_run_dir / 'weights' / 'best.pt'}")
        log(f"Last weights: {actual_run_dir / 'weights' / 'last.pt'}")
        log(f"Metadata: {metadata_path}")
        missing = [name for name, present in outputs.items() if not present]
        if missing:
            log(f"WARNING: expected output(s) missing: {', '.join(missing)}")
        else:
            log("All expected training outputs are present.")
        return 0

    except KeyboardInterrupt:
        log("Training interrupted by user. Checkpoints may exist in the run directory.")
        return 130
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        log("Training did not complete successfully.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
