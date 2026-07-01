#!/usr/bin/env python
"""Project2 real-only baseline configuration.

This self-contained submission package focuses on reproducing the packaged mixed
experiment results. Raw real IMU data, model checkpoints, and full training
modules are not included, so this script records the real-only baseline
configuration but does not retrain a model by default.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).parent
if not SCRIPT_DIR.is_absolute():
    SCRIPT_DIR = Path.cwd() / SCRIPT_DIR
PROJECT2_ROOT = SCRIPT_DIR.parent


def print_config(config: dict[str, Any]) -> None:
    for key, value in config.items():
        print(f"{key}: {value}")


def reproduce_packaged_results() -> None:
    """Regenerate result CSVs and figures from packaged source outputs."""
    evaluate_script = SCRIPT_DIR / "evaluate_stage1234.py"
    plot_script = SCRIPT_DIR / "plot_joint_angle_curves.py"
    sys.argv = [str(evaluate_script)]
    runpy.run_path(str(evaluate_script), run_name="__main__")
    sys.argv = [str(plot_script)]
    runpy.run_path(str(plot_script), run_name="__main__")

CONFIG: dict[str, Any] = {
    "training_mode": "real IMU only baseline",
    "real_data_root_in_original_project": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
    "stage1_label_set": "knee_ankle",
    "window_length": 120,
    "stride": 20,
    "learning_rate": 3e-4,
    "max_epochs": 240,
    "batch_size": 96,
    "patience": 35,
    "weight_decay": 1e-4,
    "gradient_clip_norm": 1.0,
    "dropout": 0.15,
    "note": "Full real-only retraining requires raw data and original project model/data modules, which are not included in this lightweight submission package.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Show real-only baseline config.")
    parser.add_argument("--reproduce_results", action="store_true", help="Regenerate packaged mixed-experiment results from source_outputs/ for convenience.")
    args = parser.parse_args()
    print_config(CONFIG)
    if args.reproduce_results:
        reproduce_packaged_results()
    else:
        print("\nNo retraining was started. This package does not include raw data/checkpoints for full real-only training.")


if __name__ == "__main__":
    main()
