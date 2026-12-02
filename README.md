<div align="center">

# SiteSentinel AI

**AI-assisted construction safety monitoring for PPE compliance review.**

Person and PPE detection, multi-object tracking, conservative missing-PPE evidence gates, and local review dashboards.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%20%7C%20YOLO11-111F68)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-7-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tests](https://img.shields.io/badge/tests-109%20unittest-2ea44f)](tests/)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange)](#limitations-and-responsible-use)
[![Report](https://img.shields.io/badge/report-PDF-red)](SiteSentinel_AI_Technical_Report.pdf)
[![GitHub last commit](https://img.shields.io/github/last-commit/Saif-jaber/sitesentinel-ai)](https://github.com/Saif-jaber/sitesentinel-ai/commits/main)
[![GitHub stars](https://img.shields.io/github/stars/Saif-jaber/sitesentinel-ai?style=social)](https://github.com/Saif-jaber/sitesentinel-ai/stargazers)

[Overview](#overview) · [Features](#key-features) · [Architecture](#architecture) · [Results](#results) · [Datasets](#datasets) · [Getting Started](#getting-started) · [Training](#training) · [Limitations](#limitations-and-responsible-use)

</div>

---

## Overview

SiteSentinel AI is a local, research-grade computer-vision system for reviewing whether construction workers appear to be wearing required personal protective equipment (PPE). It combines a COCO-pretrained person detector with a fine-tuned 3-class PPE detector (`helmet`, `head`, `vest`), associates PPE detections to worker candidates, applies conservative evidence gates, and then tracks potential observations across video.

The system is intentionally designed to emit **potential missing-PPE observations for human review**, not confirmed violations. It ships with a Streamlit review console, a React dashboard backed by a Starlette API, reproducible evaluation scripts, trained model weights, and a full technical report.

> **Scope:** this is a local demonstration and research prototype. It is not a deployed multi-user service and does not support live cameras, RTSP, edge deployment, or real-time operation.

### Highlights

- **Two-detector pipeline** — independent person and PPE detectors running on every decoded frame.
- **Conservative evidence gates** — visibility, association, torso, scene-support, and competing-detection checks before a potential alert is raised.
- **Tracking + temporal persistence** — ByteTrack IDs for people, with frame-level and track-level temporal logic.
- **Two review front ends** — a multipage Streamlit console and a React/TypeScript dashboard served by Starlette.
- **Reproducible evaluation** — strict deduplication audit, scene-grouped splits, held-out protocols, and 109 unit tests.
- **Honest reporting** — explicit caveats for every operational video result and no claims of human-verified accuracy where ground truth does not exist.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Results](#results)
- [Datasets](#datasets)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Training](#training)
- [Reproducing Evaluation](#reproducing-evaluation)
- [Models and Checksums](#models-and-checksums)
- [Evaluation Protocol](#evaluation-protocol)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Tech Stack](#tech-stack)
- [Report and Figures](#report-and-figures)
- [Roadmap](#roadmap)
- [Topics](#topics)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Key Features

### Detection and association

- Separate COCO person detector and custom PPE detector, each validated against an expected class map before inference.
- PPE classes: `0 = helmet`, `1 = head`, `2 = vest`.
- Geometric person–PPE association with explicit `associated`, `uncertain`, and `unassigned` states.
- Confidence thresholds, IoU thresholds, and visibility gates configurable through `DetectionConfig` and `ViolationConfig`.

### Violation evidence gates

A potential missing-item observation is only produced when the evidence supports it:

- Person confidence, height, aspect ratio, clipping, and overlap checks.
- Torso visibility checks for vest evidence.
- Scene-level support (at least one reliable vest class detection and head/helmet evidence in the frame).
- Competing unassigned PPE checks near the torso or head.
- Helmet/head conflict detection.
- All outputs are labeled `POTENTIAL_*`; the system never claims a confirmed violation.

### Video and tracking

- ByteTrack person tracking; PPE detections are intentionally left untracked and associated to people.
- Frame-level status, track-level temporal persistence, and continuity-event reporting.
- Annotated video rendering, CSV/JSON exports, and dashboard playback.
- Upload validation and ffmpeg-based H.264 web transcoding when needed.

### Review dashboards

- **Streamlit console** with Overview, Video Monitoring, Worker Monitoring, Alerts, Analytics, and Video History pages.
- **React dashboard** with upload, live job status, alert list, track statistics, and annotated playback.
- Single-worker `JobManager` serializes inference and prevents overlapping heavy jobs.
- Human review decisions: supported, unsupported, or unlabelable.

### Engineering quality

- 109 `unittest` tests across detection, association, violation logic, video, evaluation, dashboard, backend, and robustness phases.
- Deterministic training configuration and metadata capture.
- Strict dataset deduplication using SHA-256 plus dHash, with a residual cross-split audit.
- No dataset images, generated outputs, virtual environments, or `node_modules` committed.

---

## Screenshots

| Review dashboard | Inference pipeline |
|:---:|:---:|
| ![SiteSentinel dashboard](report_figures/fig23_dashboard_ui.png) | ![Inference pipeline](report_figures/fig19_pipeline_diagram.png) |
| **System architecture** | **PPE clean vs. legacy test** |
| ![System architecture](report_figures/fig20_system_architecture.png) | ![PPE clean vs legacy](report_figures/fig31_ppe_clean_vs_legacy.png) |

More figures, including dataset audits, error analysis, and qualitative comparisons, are in [`report_figures/`](report_figures/) with an annotated index in [`FIGURE_INDEX.md`](report_figures/FIGURE_INDEX.md).

---

## Architecture

```text
Video upload / local video
          |
          v
  +-------------------+        +----------------------+
  | Person detector   |        | PPE detector         |
  | COCO YOLOv8n      |        | fine-tuned YOLOv8n   |
  | class = person    |        | helmet/head/vest     |
  +---------+---------+        +----------+-----------+
            |                             |
            +-------------+---------------+
                          |
                          v
                +--------------------+
                | Association        |
                | person <-> PPE     |
                | geometry + conf    |
                +---------+----------+
                          |
                          v
                +--------------------+
                | Evidence gates     |
                | visibility, torso, |
                | scene support,     |
                | competing dets     |
                +---------+----------+
                          |
                          v
                +--------------------+
                | Temporal logic     |
                | frame + track      |
                | persistence        |
                +---------+----------+
                          |
                          v
        CSV / JSON / annotated video / dashboards
```

The backend is a Starlette application with a single-worker job manager. The React build is served as static files from the same process; the Streamlit console reads the local run store independently.

---

## How It Works

1. **Decode and validate** — supported video formats are validated and optionally transcoded for browser playback.
2. **Detect people** — the COCO person detector runs with a configurable confidence threshold; ByteTrack assigns IDs during video processing.
3. **Detect PPE** — the custom detector predicts `helmet`, `head`, and `vest` boxes independently.
4. **Associate** — person boxes are matched to PPE detections using overlap, containment, and confidence-aware scoring.
5. **Gate the evidence** — the violation layer checks person reliability, torso visibility, scene-level support, conflicting head/helmet evidence, and unassigned PPE near the target region.
6. **Track over time** — frame-level states are accumulated into track-level potential observations with temporal persistence.
7. **Review** — alerts, tracks, per-frame status, and annotated video are written to the run store and surfaced in the dashboards.

Key modules:

| Module | Responsibility |
|---|---|
| `src/detection/pipeline.py` | `CombinedDetector`, class-map validation, image/frame inference, rendering |
| `src/association/matcher.py` | Person–PPE association and association states |
| `src/violation/inference.py` | Conservative evidence gates and worker-level assessments |
| `src/video/` | Video I/O, tracking, temporal logic, annotated output |
| `src/evaluation/` | Box matching and evaluation reports |
| `src/dashboard/` | Job manager, run catalog, review storage, UI helpers |
| `src/experimental/` | Person recovery and partial-recovery experiments |
| `backend/server.py` | Starlette API, upload handling, video serving, static frontend |
| `app_pages/` | Streamlit multipage review console |

---

## Results

All numbers below are from the bundled technical report and evaluation artifacts. Read the caveats before quoting them.

### PPE detection

| Evaluation | Result |
|---|---|
| Strict clean PPE test (2,155 images), mAP50 | **0.8744** |
| Clean validation model selection, mAP50-95 | **0.6396** (`yolov8n_ppe`) vs **0.6386** (`yolo11n_ppe`) |
| Clean validation fixed-threshold F1 | **0.8575** vs **0.8545** |
| Legacy pre-dedup test diagnostics | 9,708 true positives, 1,113 missed boxes, 41 misclassified, 1,724 false positives |
| Deduplication audit | 221 exact groups, 1,438 near-duplicate groups, 0 residual cross-split near pairs at dHash <= 5 |

The strict clean result is the headline PPE result. The legacy pre-dedup test and its confusion matrix are retained as diagnostics only.

### Person detection and operational video checks

| Evaluation | Result |
|---|---|
| Person model selection | Baseline `yolov8n` at **960 px** selected on `val_hard`; `test_frozen` was not used for tuning or selection |
| Independent operational videos | 5 clips, **8,609 processed frames** |
| Operational throughput, baseline | **12.85 FPS** |
| Operational throughput, person 960 | **12.35 FPS** |
| Simulation stage timing | 28.0 ms, 28.0 ms, 30.9 ms mean total frame time at 448–480 px |

Operational video results are **not** human-verified accuracy. They are detection counts and throughput measurements without ground truth. The simulation timings are not production throughput.

### Dataset scale

| Dataset | Images |
|---|---:|
| PPE (3-class) | 15,500 |
| Person (scene-grouped, TU Dresden + Ultralytics) | 13,017 |
| Clean PPE train / val / test | 9,088 / 2,221 / 2,155 |

---

## Datasets

Raw dataset images and labels are **not included** in this repository due to size. The system was trained and evaluated on publicly available construction-safety datasets.

| Dataset | Use | Images | Source | License |
|---|---|---:|---|---|
| PPE (`helmet`, `head`, `vest`) | PPE detector | 15,500 | Kaggle Hard Hat Detection + Kaggle Construction Site Safety / Roboflow | See source pages |
| TU Dresden construction person | Person detector | 12,017 | [DOI 10.5281/zenodo.14884208](https://doi.org/10.5281/zenodo.14884208) | CC BY-SA 4.0 |
| Ultralytics Construction-PPE | Person detector | 1,000 | Ultralytics Construction-PPE | CC BY 4.0 |

The person split is **scene-grouped** rather than randomly split to reduce scene leakage. The PPE pipeline includes a strict SHA-256 + perceptual-hash deduplication audit that removed 911 train and 1,125 val/test images and left 9,088 clean training images.

To retrain, download the source datasets, place them under `datasets/`, and update the `path` entry in the relevant YAML files. The repository intentionally excludes the `datasets/` directory.

---

## Repository Structure

```text
.
├── app_pages/                 Streamlit pages (overview, monitoring, alerts, analytics)
├── backend/                   Starlette API + static frontend server
├── frontend/                  React 19 + TypeScript + Vite + Tailwind dashboard
├── src/
│   ├── association/           Person–PPE association
│   ├── dashboard/             Job manager, catalog, reviews, UI helpers
│   ├── data_analysis/         Dataset auditing and reports
│   ├── detection/             Combined person + PPE detector
│   ├── evaluation/            Matching and evaluation reports
│   ├── experimental/          Recovery and partial-recovery experiments
│   ├── video/                 Video I/O, tracking, temporal logic, rendering
│   └── violation/             Conservative violation evidence gates
├── scripts/                   Phase and final evaluation scripts
├── tests/                     109 unittest tests
├── runs/                      Model weights, args, and training summaries
├── report_figures/            31 figures used by the technical report
├── experiments/               Dataset-analysis artifacts
├── train.py                   Reproducible YOLOv8n training entry point
├── streamlit_app.py           Streamlit console entry point
├── requirements.txt           Pinned Python dependencies
├── run_dashboard.ps1          One-command React dashboard launcher
└── start_dashboard.cmd        Windows wrapper for run_dashboard.ps1
```

Not committed: `datasets/` (raw data), `outputs/` (generated artifacts), `.venv/`, `node_modules/`, training images/logs, and caches.

---

## Getting Started

### Prerequisites

- Python **3.12.3** (tested)
- Windows 10/11 for the recorded runs; Linux/macOS should work with equivalent commands
- Optional: CUDA-capable GPU for training (recorded runs used an RTX 4070 Laptop GPU)
- Optional: Node.js + npm for the React dashboard
- Optional: `ffmpeg` on `PATH` for browser-compatible video transcoding

The application runs on CPU, but inference is slower.

### Installation

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you need the exact CUDA 13 build from the report, install the matching PyTorch and torchvision wheels before installing `requirements.txt`.

### Run the Streamlit console

```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

Open <http://localhost:8501>.

### Run the React dashboard

```powershell
start_dashboard.cmd
```

The script installs npm packages if needed, builds the frontend, starts the API, and opens <http://127.0.0.1:8000> when ready.

Manual equivalent:

```powershell
npm --prefix frontend install
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m backend.server
```

The frontend `dist/` build is not committed; `start_dashboard.cmd` builds it automatically. For frontend development:

```powershell
npm --prefix frontend run dev
```

### Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t tests
```

Expected: **109 tests, OK**.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SITESENTINEL_HOST` | `127.0.0.1` | API bind host |
| `SITESENTINEL_PORT` | `8000` | API port |
| `SITESENTINEL_MAX_UPLOAD_BYTES` | `524288000` (500 MB) | Upload size limit |

---

## Training

Training requires a CUDA-enabled PyTorch build and a GPU. The script performs environment and dataset pre-flight checks and refuses to start if CUDA is unavailable.

1. Download the PPE dataset and place it under `datasets/ppe/`.
2. Edit the `path` entry in `datasets/ppe/data.yaml` to point at your local copy.
3. Run a pre-flight check:

```powershell
.\.venv\Scripts\python.exe train.py --check-only --name baseline_retrain
```

4. Train:

```powershell
.\.venv\Scripts\python.exe train.py --name baseline_retrain
```

Defaults: YOLOv8n, 10 epochs, 640 px, batch 8, seed 42, deterministic, AMP enabled, AdamW auto-optimizer, `close_mosaic=2`. The test split is never used for training, tuning, or model selection.

Outputs are written to `runs/site_sentinel/<name>/`, including `weights/best.pt`, `weights/last.pt`, metrics, plots, and `training_metadata.json`.

Use a fresh `--name` for each run. `--overwrite` exists but is intentionally guarded.

---

## Reproducing Evaluation

These commands require the original raw datasets and updated YAML paths. Run them from the repository root.

```powershell
.\.venv\Scripts\python.exe -B scripts\final_test_evaluation.py
.\.venv\Scripts\python.exe -B scripts\final_ppe_test_comparison.py
.\.venv\Scripts\python.exe scripts\phase7_evaluation.py --skip-val --standard-conf 0.001 --operational-conf 0.25
.\.venv\Scripts\python.exe scripts\phase8_independent_testing.py
.\.venv\Scripts\python.exe scripts\phase9_robustness.py
.\.venv\Scripts\python.exe scripts\phase11_generalization.py
.\.venv\Scripts\python.exe scripts\phase12_person_recovery.py
.\.venv\Scripts\python.exe scripts\generate_report_figures.py
```

Generated outputs are written under `outputs/`, which is intentionally not committed.

---

## Models and Checksums

The running application uses `yolov8n.pt` as the person detector and `runs/site_sentinel/yolov8n_ppe_clean/weights/best.pt` as the PPE detector.

| File | Role | SHA-256 |
|---|---|---|
| `yolov8n.pt` | COCO-pretrained person detector | `F59B3D833E2FF32E194B5BB8E08D211DC7C5BDF144B90D2C8412C47CCFC83B36` |
| `yolo11n.pt` | COCO-pretrained comparison model | `0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1` |
| `runs/site_sentinel/yolov8n_ppe_clean/weights/best.pt` | Production PPE detector | `78F56AF04499DE195BE7203F9A866BAFCCDF79987D0D9F991E379056E02BE2B0` |
| `runs/site_sentinel/yolo11n_ppe_clean/weights/best.pt` | Comparison PPE detector | `8CB7A36A4E2B2A0D7781499C601ADB7A3EF1AF83339CA28114981E5531BBA5DA` |

Verify on Windows:

```powershell
Get-FileHash <path> -Algorithm SHA256
```

---

## Evaluation Protocol

The evaluation protocol is deliberately split to avoid leakage and optimistic reporting:

- **PPE:**
  - Both checkpoints were retrained on the clean, deduplicated training split.
  - Architecture selection used clean validation only.
  - The clean 2,155-image test set was scored once after selection.
  - The original 2,751-image test split is retained only as a pre-dedup diagnostic.
  - Residual cross-split near pairs at dHash <= 5 are zero.
- **Person:**
  - Model and resolution selection used `val_hard` only.
  - `test_frozen` was held out and not used for tuning or selection.
  - Splits are scene-grouped, not randomly shuffled.
- **Operational videos:**
  - Five independent clips provide operational evidence only.
  - No human ground truth exists for those clips; no precision/recall is claimed.
- **Reporting:**
  - The clean PPE result is the headline number.
  - Legacy confusion matrices, error breakdowns, and qualitative strips are diagnostics, not headline metrics.

---

## Limitations and Responsible Use

SiteSentinel AI is a **review aid**, not an enforcement system. Important limits:

- Alerts are **potential missing-PPE observations**, not confirmed violations.
- Track IDs and worker IDs are machine-assigned candidates; identity is not verified.
- The demo videos have no human-labelled ground truth. Do not report precision or recall for them.
- Live cameras, RTSP streams, edge devices, and real-time operation are not supported.
- The dashboard is a local demonstration stack, not a deployed multi-user service; inference is serialized through one worker.
- Model behavior can degrade under occlusion, crowding, motion blur, unusual lighting, tiny objects, and domain shift.
- Do not use this system as the sole basis for disciplinary, employment, or safety-enforcement decisions.
- Always involve a human reviewer and follow applicable privacy, consent, and workplace regulations.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Detection | Ultralytics YOLOv8 / YOLO11, PyTorch, TorchVision |
| Tracking | ByteTrack via Ultralytics |
| Vision / video | OpenCV, Pillow, NumPy |
| Association and evidence logic | Custom Python geometry and rule-based gates |
| Backend | Starlette, Uvicorn, python-multipart |
| Streamlit UI | Streamlit 1.67, Altair |
| React UI | React 19, TypeScript 7, Vite 8, Tailwind CSS 3, lucide-react |
| Data / reporting | pandas, PyArrow, matplotlib, PyYAML |
| Testing | Python `unittest` (109 tests) |
| Platform | Windows (recorded), CPU inference supported |

---

## Report and Figures

- Full technical report: [`SiteSentinel_AI_Technical_Report.pdf`](SiteSentinel_AI_Technical_Report.pdf)
- Figure index with sourcing notes and reporting caveats: [`report_figures/FIGURE_INDEX.md`](report_figures/FIGURE_INDEX.md)
- Setup and reproduction notes: [`SETUP.txt`](SETUP.txt)

The report figures are regenerated by `scripts/generate_report_figures.py`.

---

## Roadmap

- [ ] Calibrated violation probabilities instead of fixed evidence thresholds
- [ ] Active-learning loop from human review decisions
- [ ] Additional PPE classes and stronger small-object performance
- [ ] Optional RTSP / live-stream ingestion (currently out of scope)
- [ ] Packaged deployment profile with authentication and multi-user job isolation
- [ ] Dataset manifests published as a separate release artifact

Roadmap items are possible extensions, not commitments.

---

## Topics

`computer-vision` · `object-detection` · `ppe-detection` · `construction-safety` · `yolov8` · `yolo11` · `ultralytics` · `deep-learning` · `pytorch` · `opencv` · `bytetrack` · `streamlit` · `react` · `typescript` · `starlette` · `dashboard` · `safety-monitoring` · `video-analytics` · `python`

If you maintain this repository, add these under **Settings → General → Topics** on GitHub.

---

## Citation

If you reference this project, use:

```bibtex
@misc{jaber_sitesentinel_ai,
  author       = {Saif Jaber},
  title        = {SiteSentinel AI: AI-Assisted Construction PPE Safety Monitoring},
  year         = {2026},
  howpublished = {\url{https://github.com/Saif-jaber/sitesentinel-ai}},
  note         = {Research prototype; see the bundled technical report}
}
```

---

## License

No license file is currently included in this repository. Until a license is added, all rights are reserved by the author. Please contact the author for reuse, redistribution, or commercial-use permission.

Third-party datasets retain their own licenses and attribution requirements; see [Datasets](#datasets).

---

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8, YOLO11, and ByteTrack tooling.
- TU Dresden for the construction-person dataset (CC BY-SA 4.0, DOI 10.5281/zenodo.14884208).
- Ultralytics for the Construction-PPE person images (CC BY 4.0).
- The Kaggle Hard Hat Detection and Construction Site Safety / Roboflow sources for the PPE data.
- The open-source Python, Streamlit, React, and Starlette communities.

---

<div align="center">

**Built for careful, human-in-the-loop safety review — not automated enforcement.**

</div>
