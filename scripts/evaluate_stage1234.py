#!/usr/bin/env python
"""Regenerate Project2 Stage1-Stage4 metric CSV files from packaged outputs.

This script is self-contained inside Project2_Submission. By default it reads
`source_outputs/` and writes standardized CSV tables to `results/`.
It does not require the original project directory, checkpoints, or raw data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
if not SCRIPT_DIR.is_absolute():
    SCRIPT_DIR = Path.cwd() / SCRIPT_DIR
PROJECT2_ROOT = SCRIPT_DIR.parent
DEFAULT_SOURCE_DIR = Path("source_outputs")
DEFAULT_OUTPUT_DIR = Path("results")


def package_path(path: str | Path) -> Path:
    """Resolve a path relative to Project2_Submission unless it is absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == PROJECT2_ROOT.name:
        return PROJECT2_ROOT.parent / p
    return PROJECT2_ROOT / p


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required metrics file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Project2 result CSV files from packaged outputs.")
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR, help="Packaged source outputs directory.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for standardized CSV files.")
    args = parser.parse_args()

    src = package_path(args.source_dir)
    out = package_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    stage1 = load_json(src / "stage1" / "test_metrics_real_only.json")
    stage2 = load_json(src / "stage2" / "test_metrics_real_only.json")
    stage3 = load_json(src / "stage3" / "test_metrics_real_only.json")
    stage4 = load_json(src / "stage4" / "continuous_trial_weighted_fusion" / "test_metrics.json")

    pd.DataFrame([
        {"stage": "stage1", "target": "knee_ankle_positions", "rmse": stage1.get("rmse_mm"), "mae": stage1.get("mae_mm"), "nrmse": "", "pcc": "", "r2": "", "unit": "mm", "extra_metric": "", "extra_value": "", "n": stage1.get("test_real_windows")},
        {"stage": "stage2", "target": "all_lower_joint_positions", "rmse": stage2.get("rmse_mm"), "mae": stage2.get("mae_mm"), "nrmse": "", "pcc": "", "r2": "", "unit": "mm", "extra_metric": "mpjpe_mm", "extra_value": stage2.get("mpjpe_mm"), "n": stage2.get("test_real_windows")},
        {"stage": "stage3", "target": "6d_rotations", "rmse": stage3.get("rot6d_rmse"), "mae": stage3.get("rot6d_mae"), "nrmse": "", "pcc": "", "r2": "", "unit": "rot6d", "extra_metric": "geodesic_error_deg", "extra_value": stage3.get("geodesic_error_deg"), "n": stage3.get("test_real_windows")},
        {"stage": "stage4", "target": "sagittal_angles_continuous_weighted", "rmse": stage4.get("overall", {}).get("rmse_deg"), "mae": stage4.get("overall", {}).get("mae_deg"), "nrmse": "", "pcc": stage4.get("overall", {}).get("pcc"), "r2": stage4.get("overall", {}).get("r2"), "unit": "deg", "extra_metric": "num_test_trials", "extra_value": stage4.get("num_test_trials"), "n": stage4.get("overall", {}).get("n")},
    ]).to_csv(out / "stage_summary.csv", index=False)

    rows: list[dict[str, Any]] = []
    for joint, value in stage3.get("per_joint_geodesic_error_deg", {}).items():
        rows.append({"source": "stage3", "plane": "rotation", "joint_or_angle": joint, "rmse_deg": "", "mae_deg": "", "nrmse": "", "pcc": "", "r2": "", "metric": "geodesic_error_deg", "value": value, "n": stage3.get("test_real_windows")})

    metric_files = [
        (src / "stage4" / "continuous_trial_weighted_fusion" / "per_angle_metrics.csv", "sagittal_yz"),
        (src / "stage4_frontal_xz" / "per_angle_metrics_frontal_xz_weighted.csv", "frontal_xz"),
    ]
    for path, plane in metric_files:
        if not path.exists():
            continue
        for _, row in pd.read_csv(path).iterrows():
            rows.append({"source": "stage4", "plane": plane, "joint_or_angle": row.get("angle", ""), "rmse_deg": row.get("rmse_deg", ""), "mae_deg": row.get("mae_deg", ""), "nrmse": "", "pcc": row.get("pcc", ""), "r2": row.get("r2", ""), "metric": "angle_error", "value": "", "n": row.get("n", "")})
    pd.DataFrame(rows).to_csv(out / "per_joint_metrics.csv", index=False)

    per_trial_path = src / "stage4" / "continuous_trial_weighted_fusion" / "per_trial_metrics.csv"
    if not per_trial_path.exists():
        raise FileNotFoundError(f"Missing required per-trial metrics file: {per_trial_path}")
    per_trial = pd.read_csv(per_trial_path)
    per_trial.to_csv(out / "per_trial_metrics.csv", index=False)

    per_subject = per_trial.groupby("subject_id").agg(
        num_trials=("trial_id", "nunique"),
        num_frames=("num_frames", "sum"),
        rmse_deg_mean=("rmse_deg", "mean"),
        mae_deg_mean=("mae_deg", "mean"),
        pcc_mean=("pcc", "mean"),
        r2_mean=("r2", "mean"),
        n_total=("n", "sum"),
    ).reset_index()
    per_subject.to_csv(out / "per_subject_metrics.csv", index=False)
    print(f"Wrote metrics to {out}")


if __name__ == "__main__":
    main()
