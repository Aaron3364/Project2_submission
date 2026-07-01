#!/usr/bin/env python
"""Plot Project2 Stage4 joint-angle curves from packaged prediction CSV files.

This script is self-contained inside Project2_Submission. By default it reads
`source_outputs/` and writes generated figures to `figures/generated_*`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
if not SCRIPT_DIR.is_absolute():
    SCRIPT_DIR = Path.cwd() / SCRIPT_DIR
PROJECT2_ROOT = SCRIPT_DIR.parent
DEFAULT_SOURCE_DIR = Path("source_outputs")
DEFAULT_OUTPUT_DIR = Path("figures")
SAGITTAL_CSV = Path("stage4/continuous_trial_weighted_fusion/stage4_continuous_weighted_angle_predictions.csv")
FRONTAL_CSV = Path("stage4_frontal_xz/stage4_frontal_xz_angle_predictions_weighted_by_trial.csv")


def package_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == PROJECT2_ROOT.name:
        return PROJECT2_ROOT.parent / p
    return PROJECT2_ROOT / p


def safe_filename(text: str) -> str:
    return text.replace("/", "_").replace("\\", "_").replace(" ", "_")


def plot_plane(csv_path: Path, output_dir: Path, plane_label: str) -> None:
    if not csv_path.exists():
        print(f"Skipping missing prediction CSV: {csv_path}")
        return
    df = pd.read_csv(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_cols = [col for col in ("subject_id", "trial_id") if col in df.columns]
    if len(trial_cols) < 2:
        df["subject_id"] = "unknown"
        df["trial_id"] = "trial"
        trial_cols = ["subject_id", "trial_id"]

    pred_cols = [
        col for col in df.columns
        if col.startswith("pred_") and f"gt_{col[len('pred_'):]}" in df.columns
    ]
    for (subject, trial), group in df.groupby(trial_cols):
        frame = group["frame"] if "frame" in group.columns else range(len(group))
        for pred_col in pred_cols:
            gt_col = pred_col.replace("pred_", "gt_", 1)
            angle_name = pred_col.replace("pred_", "").replace("_deg", "")
            plt.figure(figsize=(10, 4))
            plt.plot(frame, group[gt_col], label="Ground truth", linewidth=2)
            plt.plot(frame, group[pred_col], label="Prediction", linewidth=1.6)
            plt.xlabel("Frame")
            plt.ylabel("Joint angle (degree)")
            plt.title(f"{subject} {trial} {angle_name} {plane_label}")
            plt.legend()
            plt.tight_layout()
            filename = safe_filename(f"{subject}_{trial}_{angle_name}_{plane_label}.png")
            plt.savefig(output_dir / filename, dpi=180)
            plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Project2 Stage4 joint-angle curves.")
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR, help="Packaged source outputs directory.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Figure output directory.")
    args = parser.parse_args()

    src = package_path(args.source_dir)
    out = package_path(args.output_dir)
    plot_plane(src / SAGITTAL_CSV, out / "generated_sagittal", "sagittal")
    plot_plane(src / FRONTAL_CSV, out / "generated_frontal_xz", "frontal_xz")
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    main()
