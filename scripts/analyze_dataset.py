"""Phase 1 — reproducible dataset analysis CLI.

Usage (from the project root, using the project venv):

    .venv\\Scripts\\python.exe scripts\\analyze_dataset.py --dataset both
    .venv\\Scripts\\python.exe scripts\\analyze_dataset.py --dataset ppe
    .venv\\Scripts\\python.exe scripts\\analyze_dataset.py --dataset jhboyo

Outputs are written under experiments/phase1_dataset_analysis/ by default.
The datasets themselves are never modified.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_analysis import analyze_dataset, resolve_dataset
from src.data_analysis.analyze import DatasetAnalysis
from src.data_analysis.plots import generate_charts
from src.data_analysis.report import write_report


def progress_printer(split: str, done: int, total: int) -> None:
    if total == 0:
        print(f"  [{split}] scanning...")
    elif done >= total:
        print(f"  [{split}] {done:,}/{total:,} images analysed")
    else:
        print(f"  [{split}] {done:,}/{total:,} images")


def run_dataset(project_root: Path, name: str, out_root: Path,
                max_images: int | None, max_issues: int,
                make_charts: bool, make_report: bool) -> DatasetAnalysis:
    print("=" * 70)
    print(f"Analysing dataset: {name}")
    print("=" * 70)

    started = time.perf_counter()
    spec = resolve_dataset(project_root, name)
    analysis = analyze_dataset(
        spec, max_issues=max_issues, progress=progress_printer, max_images=max_images
    )
    elapsed = time.perf_counter() - started

    out_dir = out_root if name == "ppe" else out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    analysis.export_csv(out_dir)
    analysis.export_json(out_dir / "summary.json")

    if make_charts:
        chart_dir = out_dir / "charts"
        charts = generate_charts(analysis, chart_dir)
        print(f"  saved {len(charts)} charts to {chart_dir}")

    if make_report:
        report_path = write_report(analysis, out_dir / "report.md")
        print(f"  saved report to {report_path}")

    counts = analysis.overall_class_counts()
    print(
        f"  images={analysis.total_images():,} objects={analysis.total_objects():,} "
        f"class_counts={counts.tolist()} elapsed={elapsed:.1f}s"
    )
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="SiteSentinel AI Phase 1 dataset analysis")
    parser.add_argument("--dataset", choices=["ppe", "jhboyo", "both"], default="both")
    parser.add_argument(
        "--out", type=Path,
        default=PROJECT_ROOT / "experiments" / "phase1_dataset_analysis",
        help="Output directory (default: experiments/phase1_dataset_analysis)",
    )
    parser.add_argument("--max-images", type=int, default=None,
                        help="Cap images per split (quick smoke test only)")
    parser.add_argument("--max-issues", type=int, default=20000)
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = ["ppe", "jhboyo"] if args.dataset == "both" else [args.dataset]
    results = {}
    for name in datasets:
        results[name] = run_dataset(
            PROJECT_ROOT, name, out_root,
            args.max_images, args.max_issues,
            not args.no_charts, not args.no_report,
        )

    if len(results) > 1:
        combined = []
        combined.append("# Phase 1 — Dataset Analysis Report\n")
        combined.append(
            "This report was generated directly from the dataset files by "
            "`scripts/analyze_dataset.py`. No values are hand-written.\n"
        )
        combined.append("## Dataset comparison\n")
        combined.append("| Dataset | Images | Objects | Classes | Test split |")
        combined.append("|---|---|---|---|---|")
        for name, analysis in results.items():
            combined.append(
                f"| `{name}` | {analysis.total_images():,} | "
                f"{analysis.total_objects():,} | "
                f"{', '.join(analysis.class_names)} | "
                f"{'yes' if 'test' in analysis.splits else 'no'} |"
            )
        combined.append("")
        combined.append(
            "The two datasets are **different sources with different class schemas** "
            "and were analysed independently. They are not merged.\n"
        )
        combined.append("---\n")
        combined.append(
            "## Primary dataset — PPE\n\n"
            "See the full primary report at [`report.md`](report.md). "
            "The section below is the same generated content.\n"
        )
        for name, analysis in results.items():
            if name == "ppe":
                from src.data_analysis.report import report_section
                combined.append(report_section(analysis))
        combined.append("\n---\n")
        combined.append("## Secondary dataset — jhboyo (independent, not merged)\n")
        for name, analysis in results.items():
            if name == "jhboyo":
                from src.data_analysis.report import report_section
                section = report_section(analysis)
                combined.append(section.replace("charts/", "jhboyo/charts/"))
        combined_path = out_root / "PHASE1_REPORT.md"
        combined_path.write_text("\n".join(combined), encoding="utf-8")
        print(f"\nCombined report: {combined_path}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
