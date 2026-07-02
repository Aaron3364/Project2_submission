#!/usr/bin/env python
"""Project2 real-only baseline entry point.

This wrapper can regenerate packaged mixed-experiment outputs for convenience,
or call the included full real-only Stage1-Stage4 training pipeline under
``model_code/`` when the processed real IMU dataset is provided.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).parent
if not SCRIPT_DIR.is_absolute():
    SCRIPT_DIR = Path.cwd() / SCRIPT_DIR
PROJECT2_ROOT = SCRIPT_DIR.parent
MODEL_CODE_DIR = PROJECT2_ROOT / "model_code"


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


def run_full_training(
    cpu: bool = False,
    rebuild_cache: bool = False,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    output_dir: str | None = None,
    split_unit: str | None = None,
) -> None:
    """Run the full real-only two-shank Stage1-Stage4 training pipeline."""
    training_script = MODEL_CODE_DIR / "run_s1s2_mocap_s3_frame_stage1234.py"
    argv = [
        str(training_script),
        "--data_root",
        str(PROJECT2_ROOT / "data" / "processed_s1s2_mocap_s3_frame_no_extra_gravity_removal"),
        "--output_dir",
        str(PROJECT2_ROOT / output_dir) if output_dir else str(PROJECT2_ROOT / "training_outputs" / "real_only_S1S2_stage1234_w120"),
        "--cache_dir",
        str(PROJECT2_ROOT / "training_outputs" / "_prepared_caches"),
        "--seq_len",
        str(CONFIG["window_length"]),
        "--stride",
        str(CONFIG["stride"]),
        "--split_unit",
        split_unit or CONFIG["split_unit"],
        "--stage1_label_set",
        CONFIG["stage1_label_set"],
        "--batch_size",
        str(batch_size or CONFIG["batch_size"]),
        "--max_epochs",
        str(max_epochs or CONFIG["max_epochs"]),
        "--patience",
        str(CONFIG["patience"]),
        "--learning_rate",
        str(CONFIG["learning_rate"]),
        "--weight_decay",
        str(CONFIG["weight_decay"]),
        "--gradient_clip_norm",
        str(CONFIG["gradient_clip_norm"]),
        "--dropout",
        str(CONFIG["dropout"]),
    ]
    if cpu:
        argv.append("--cpu")
    if rebuild_cache:
        argv.append("--rebuild_cache")

    sys.path.insert(0, str(MODEL_CODE_DIR))
    sys.argv = argv
    os.chdir(PROJECT2_ROOT)
    runpy.run_path(str(training_script), run_name="__main__")

CONFIG: dict[str, Any] = {
    "training_mode": "real IMU only baseline",
    "expected_real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
    "stage1_label_set": "knee_ankle",
    "split_unit": "trial",
    "window_length": 120,
    "stride": 20,
    "learning_rate": 3e-4,
    "max_epochs": 240,
    "batch_size": 96,
    "patience": 35,
    "weight_decay": 1e-4,
    "gradient_clip_norm": 1.0,
    "dropout": 0.15,
    "note": "Full model/training code and compact processed real IMU data/labels are included. Upstream raw IMU/Mocap files are not included.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project2 real-only baseline wrapper.")
    parser.add_argument("--dry_run", action="store_true", help="Print the packaged training configuration without running training.")
    parser.add_argument("--reproduce_results", action="store_true", help="Regenerate packaged mixed-experiment results from source_outputs/ for convenience.")
    parser.add_argument("--run_training", action="store_true", help="Run the full real-only Stage1-Stage4 training pipeline from model_code/. Requires processed data under Project2_Submission/data/.")
    parser.add_argument("--max_epochs", type=int, default=None, help="Override max epochs when --run_training is used. Useful for smoke tests.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size when --run_training is used.")
    parser.add_argument("--output_dir", default=None, help="Package-relative output directory when --run_training is used.")
    parser.add_argument("--split_unit", choices=["window", "trial"], default=None, help="Override real-only split unit when --run_training is used. Default is trial.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU when --run_training is used.")
    parser.add_argument("--rebuild_cache", action="store_true", help="Rebuild cached window datasets when --run_training is used.")
    args = parser.parse_args()
    print_config(CONFIG)
    if args.reproduce_results:
        reproduce_packaged_results()
    if args.run_training:
        run_full_training(
            cpu=args.cpu,
            rebuild_cache=args.rebuild_cache,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            split_unit=args.split_unit,
        )
    if args.dry_run or (not args.reproduce_results and not args.run_training):
        print("\nNo action was started. Use --reproduce_results for packaged outputs or --run_training for full training.")


if __name__ == "__main__":
    main()
