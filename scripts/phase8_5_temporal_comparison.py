"""Compare Phase 8 alert records before and after the temporal accounting fix."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    format_float,
    markdown_table,
    read_csv,
    write_csv,
    write_json,
    write_text,
)

DEFAULT_BASELINE = PROJECT_ROOT / "outputs" / "phase8_independent_testing"
DEFAULT_FIXED = (
    PROJECT_ROOT / "outputs" / "phase8_5_robustness" / "phase8_temporal_fixed"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "outputs" / "phase8_5_robustness" / "temporal_fix"
)
COMPARISON_FIELDS = (
    "video_key",
    "alert_id",
    "track_id",
    "baseline_present",
    "fixed_present",
    "baseline_start_frame",
    "fixed_start_frame",
    "start_frame_delta",
    "baseline_start_seconds",
    "fixed_start_seconds",
    "start_time_delta_seconds",
    "baseline_duration_seconds",
    "fixed_duration_seconds",
    "duration_delta_seconds",
    "baseline_observations",
    "fixed_observations",
    "observations_delta",
    "baseline_potential_observations",
    "fixed_potential_observations",
    "potential_observations_delta",
    "end_reason",
    "potential_types",
    "worker_ids",
)


def to_float(value, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(str(value))
    except (TypeError, ValueError):
        return default


def to_int(value, default: int = 0) -> int:
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summary_stats(values: list[float]) -> dict:
    clean = [float(value) for value in values]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
            "sum": None,
        }
    return {
        "count": len(clean),
        "mean": round(statistics.mean(clean), 6),
        "median": round(statistics.median(clean), 6),
        "p10": round(quantile(clean, 0.10), 6),
        "p90": round(quantile(clean, 0.90), 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
        "sum": round(sum(clean), 6),
    }


def load_alerts(phase8_dir: Path) -> list[dict]:
    path = phase8_dir / "videos" / "alerts.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    _, source_rows = read_csv(path)
    rows = []
    for row in source_rows:
        start_time = to_float(row.get("start_time_seconds"))
        end_time = to_float(row.get("end_time_seconds"))
        rows.append(
            {
                "video_key": Path(str(row.get("video", ""))).stem,
                "alert_id": str(row.get("alert_id", "")),
                "track_id": str(row.get("track_id", "")),
                "start_frame": to_int(row.get("start_frame")),
                "start_time_seconds": start_time,
                "end_time_seconds": end_time,
                "duration_seconds": round(max(0.0, end_time - start_time), 6),
                "observations": to_int(row.get("observations")),
                "potential_observations": to_int(
                    row.get("potential_observations")
                ),
                "end_reason": str(row.get("end_reason", "")),
                "potential_types": str(row.get("potential_types", "")),
                "worker_ids": str(row.get("worker_ids", "")),
            }
        )
    return rows


def alert_key(row: dict) -> tuple[str, str, str]:
    return (row["video_key"], row["alert_id"], row["track_id"])


def compare_alerts(baseline: list[dict], fixed: list[dict]) -> list[dict]:
    baseline_by_key = {alert_key(row): row for row in baseline}
    fixed_by_key = {alert_key(row): row for row in fixed}
    keys = sorted(set(baseline_by_key) | set(fixed_by_key))
    rows = []
    for key in keys:
        base = baseline_by_key.get(key)
        changed = fixed_by_key.get(key)
        row = {
            "video_key": key[0],
            "alert_id": key[1],
            "track_id": key[2],
            "baseline_present": base is not None,
            "fixed_present": changed is not None,
        }
        if base is not None:
            row.update(
                {
                    "baseline_start_frame": base["start_frame"],
                    "baseline_start_seconds": base["start_time_seconds"],
                    "baseline_duration_seconds": base["duration_seconds"],
                    "baseline_observations": base["observations"],
                    "baseline_potential_observations": base[
                        "potential_observations"
                    ],
                }
            )
        if changed is not None:
            row.update(
                {
                    "fixed_start_frame": changed["start_frame"],
                    "fixed_start_seconds": changed["start_time_seconds"],
                    "fixed_duration_seconds": changed["duration_seconds"],
                    "fixed_observations": changed["observations"],
                    "fixed_potential_observations": changed[
                        "potential_observations"
                    ],
                    "end_reason": changed["end_reason"],
                    "potential_types": changed["potential_types"],
                    "worker_ids": changed["worker_ids"],
                }
            )
            if base is not None:
                row.update(
                    {
                        "start_frame_delta": changed["start_frame"]
                        - base["start_frame"],
                        "start_time_delta_seconds": round(
                            changed["start_time_seconds"]
                            - base["start_time_seconds"],
                            6,
                        ),
                        "duration_delta_seconds": round(
                            changed["duration_seconds"]
                            - base["duration_seconds"],
                            6,
                        ),
                        "observations_delta": changed["observations"]
                        - base["observations"],
                        "potential_observations_delta": changed[
                            "potential_observations"
                        ]
                        - base["potential_observations"],
                    }
                )
        rows.append(row)
    return rows


def per_video_stats(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["video_key"])].append(row)
    stats = []
    for video_key in sorted(grouped):
        video_rows = grouped[video_key]
        matched = [row for row in video_rows if "start_frame_delta" in row]
        stats.append(
            {
                "video_key": video_key,
                "alerts": len(video_rows),
                "matched": len(matched),
                "baseline_observations": sum(
                    int(row.get("baseline_observations", 0))
                    for row in video_rows
                ),
                "fixed_observations": sum(
                    int(row.get("fixed_observations", 0))
                    for row in video_rows
                ),
                "baseline_potential_observations": sum(
                    int(row.get("baseline_potential_observations", 0))
                    for row in video_rows
                ),
                "fixed_potential_observations": sum(
                    int(row.get("fixed_potential_observations", 0))
                    for row in video_rows
                ),
                "mean_start_shift_frames": (
                    round(
                        -statistics.mean(
                            int(row["start_frame_delta"])
                            for row in matched
                        ),
                        4,
                    )
                    if matched
                    else None
                ),
                "max_start_shift_frames": (
                    -min(int(row["start_frame_delta"]) for row in matched)
                    if matched
                    else None
                ),
            }
        )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Phase 8 alert records before and after the temporal fix."
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--fixed", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    baseline = load_alerts(args.baseline)
    fixed = load_alerts(args.fixed)
    rows = compare_alerts(baseline, fixed)
    matched = [row for row in rows if "start_frame_delta" in row]
    start_deltas = [int(row["start_frame_delta"]) for row in matched]
    unmatched = [row for row in rows if "start_frame_delta" not in row]

    summary = {
        "baseline_dir": str(args.baseline.resolve()),
        "fixed_dir": str(args.fixed.resolve()),
        "baseline_alerts": len(baseline),
        "fixed_alerts": len(fixed),
        "matched_alerts": len(matched),
        "unmatched_alerts": len(unmatched),
        "all_matched_alerts_start_earlier": bool(start_deltas)
        and all(delta < 0 for delta in start_deltas),
        "start_frame_delta": summary_stats(start_deltas),
        "start_time_delta_seconds": summary_stats(
            [float(row["start_time_delta_seconds"]) for row in matched]
        ),
        "duration_delta_seconds": summary_stats(
            [float(row["duration_delta_seconds"]) for row in matched]
        ),
        "observations_delta": summary_stats(
            [float(row["observations_delta"]) for row in matched]
        ),
        "potential_observations_delta": summary_stats(
            [float(row["potential_observations_delta"]) for row in matched]
        ),
        "baseline_totals": {
            "observations": sum(row["observations"] for row in baseline),
            "potential_observations": sum(
                row["potential_observations"] for row in baseline
            ),
        },
        "fixed_totals": {
            "observations": sum(row["observations"] for row in fixed),
            "potential_observations": sum(
                row["potential_observations"] for row in fixed
            ),
        },
        "per_video": per_video_stats(rows),
        "notes": [
            "Negative start deltas mean the fixed alert starts earlier.",
            "Only output semantics changed; no model, detection threshold, or PPE threshold changed.",
            "No ground truth exists for these alerts, so closed-world alert precision and recall are not claimed.",
        ],
    }

    write_csv(args.output / "alert_comparison.csv", rows, COMPARISON_FIELDS)
    write_json(args.output / "comparison.json", summary)

    delta_rows = []
    for label, key, digits in (
        ("Start-frame delta (fixed - baseline)", "start_frame_delta", 4),
        ("Start time change (s)", "start_time_delta_seconds", 3),
        ("Duration change (s)", "duration_delta_seconds", 3),
        ("Observations added", "observations_delta", 3),
        ("Potential observations added", "potential_observations_delta", 3),
    ):
        stats = summary[key]
        delta_rows.append(
            {
                "metric": label,
                "mean": format_float(stats["mean"], digits),
                "median": format_float(stats["median"], digits),
                "min": format_float(stats["min"], digits),
                "max": format_float(stats["max"], digits),
                "total": format_float(stats["sum"], digits),
            }
        )

    video_rows = [
        {
            "video_key": row["video_key"],
            "alerts": row["alerts"],
            "matched": row["matched"],
            "baseline_obs": row["baseline_observations"],
            "fixed_obs": row["fixed_observations"],
            "baseline_potential": row["baseline_potential_observations"],
            "fixed_potential": row["fixed_potential_observations"],
            "mean_shift_frames": format_float(
                row["mean_start_shift_frames"], 2
            ),
            "max_shift_frames": row["max_start_shift_frames"],
        }
        for row in summary["per_video"]
    ]

    report = [
        "# Phase 8.5 - Temporal Alert Accounting Fix",
        "",
        "Status: descriptive comparison only. No alert-level ground truth exists yet.",
        "",
        "## 1. Change",
        "",
        "- `_start_alert` now anchors an alert at the earliest potential observation in the active temporal window.",
        "- The alert record now includes all threshold-window observations, not only frames from the original trigger onward.",
        "- `observations` and `potential_observations` therefore count the evidence used to start the alert.",
        "- No model checkpoint, person confidence, PPE confidence, association rule, or temporal threshold changed.",
        "",
        "## 2. Coverage",
        "",
        f"- Baseline alerts: {summary['baseline_alerts']}",
        f"- Fixed alerts: {summary['fixed_alerts']}",
        f"- Matched alerts: {summary['matched_alerts']}",
        f"- Unmatched alerts: {summary['unmatched_alerts']}",
        f"- All matched alerts start earlier: {summary['all_matched_alerts_start_earlier']}",
        "",
        "## 3. Aggregate delta",
        "",
        markdown_table(
            delta_rows,
            ["metric", "mean", "median", "min", "max", "total"],
        ),
        "",
        "Negative start and start-time deltas mean the fixed alert starts earlier. "
        "Positive duration, observation, and potential-observation deltas are expected.",
        "",
        "## 4. Per-video summary",
        "",
        markdown_table(
            video_rows,
            [
                "video_key",
                "alerts",
                "matched",
                "baseline_obs",
                "fixed_obs",
                "baseline_potential",
                "fixed_potential",
                "mean_shift_frames",
                "max_shift_frames",
            ],
        ),
        "",
        "## 5. Totals",
        "",
        "| Metric | Baseline | Fixed | Delta |",
        "|---|---:|---:|---:|",
        f"| Observations | {summary['baseline_totals']['observations']} | {summary['fixed_totals']['observations']} | {summary['fixed_totals']['observations'] - summary['baseline_totals']['observations']} |",
        f"| Potential observations | {summary['baseline_totals']['potential_observations']} | {summary['fixed_totals']['potential_observations']} | {summary['fixed_totals']['potential_observations'] - summary['baseline_totals']['potential_observations']} |",
        "",
        "## 6. Interpretation and limits",
        "",
        "- The fix does not create or remove alerts; it only changes the recorded start time and evidence counts.",
        "- Earlier starts increase alert duration and make the evidence window auditable.",
        "- The change is not evidence of better real-world alert precision or recall.",
        "- Alert quality remains blocked on human review of `annotations/alerts/alert_review.csv`.",
        "",
        "## 7. Reproduce",
        "",
        "```powershell",
        "& .venv\\Scripts\\python.exe scripts\\phase8_5_temporal_comparison.py",
        "```",
        "",
    ]
    write_text(args.output / "REPORT.md", "\n".join(report))
    print(f"Wrote {args.output / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
