#!/usr/bin/env python
"""Project2 mixed-training configuration and packaged-result reproduction.

This self-contained submission package does not include raw data, model
checkpoints, or the full training source tree. Therefore this script does not
retrain the neural networks by default. It records the exact mixed-training
configuration and can regenerate the packaged metrics/figures from
`source_outputs/` using `--reproduce_results`.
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
    "experiment_name": "mixed_real_no_extra_gravity_plus_virtual_realdef_2shank_domain_aware_stage1_knee_ankle_w120_tuned_lr3e4_ep240",
    "training_mode": "mixed real IMU + virtual IMU",
    "real_data_root_in_original_project": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
    "virtual_data_root_in_original_project": "pelvis_relative_virtual_imu_real_definition",
    "stage1_label_set": "knee_ankle",
    "domain_aware": True,
    "window_length": 120,
    "stride": 20,
    "learning_rate": 3e-4,
    "max_epochs": 240,
    "batch_size": 96,
    "patience": 35,
    "weight_decay": 1e-4,
    "gradient_clip_norm": 1.0,
    "dropout": 0.15,
    "note": "Full retraining requires raw data and original project model/data modules, which are not included in this lightweight submission package.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Show mixed-training config or reproduce packaged results.")
    parser.add_argument("--reproduce_results", action="store_true", help="Regenerate results/ CSVs and generated figures from source_outputs/.")
    args = parser.parse_args()
    print_config(CONFIG)
    if args.reproduce_results:
        reproduce_packaged_results()
    else:
        print("\nNo retraining was started. Use --reproduce_results to regenerate packaged outputs.")


if __name__ == "__main__":
    main()
