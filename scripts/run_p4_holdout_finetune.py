#!/usr/bin/env python
"""Run the P4 holdout plus P4 fine-tuning experiment.

This is a package-local reproduction entry point for the experiment:

1. Base training holds out P4 real IMU as test data.
2. P11 is excluded.
3. P4 virtual IMU is excluded from base training.
4. Remaining virtual IMU data is used for training only.
5. The pretrained base model is fine-tuned with P4 real trials and P4 virtual
   windows.  P4 real trials are split by trial into 70/15/15 train/valid/test.
6. Continuous Stage4 weighted fusion, healthy/paretic side metrics, and
   joint-level metrics are computed.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT2_ROOT = SCRIPT_DIR.parent
MODEL_CODE_DIR = PROJECT2_ROOT / "model_code"
DEFAULT_BASE_OUTPUT = PROJECT2_ROOT / "training_outputs" / "p4_holdout_base_noP11_virtualTrainOnly_lr3e4_ep240"
DEFAULT_FINETUNE_OUTPUT = PROJECT2_ROOT / "training_outputs" / "p4_holdout_finetune_ratio1_withP4virtual"


def as_project_path(path_text: str | None, default: Path) -> Path:
    if not path_text:
        return default
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT2_ROOT / path


def run_script(script: Path, argv: list[str], dry_run: bool = False) -> None:
    display = "python " + " ".join([str(script), *argv])
    print("\n" + display)
    if dry_run:
        return

    old_argv = sys.argv[:]
    old_cwd = Path.cwd()
    old_path = sys.path[:]
    try:
        sys.path.insert(0, str(MODEL_CODE_DIR))
        sys.argv = [str(script), *argv]
        os.chdir(PROJECT2_ROOT)
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        os.chdir(old_cwd)


def base_training_args(args: argparse.Namespace, base_output: Path) -> list[str]:
    argv = [
        "--real_data_root",
        str(PROJECT2_ROOT / "data" / "processed_s1s2_mocap_s3_frame_no_extra_gravity_removal"),
        "--virtual_data_root",
        str(PROJECT2_ROOT / "data" / "pelvis_relative_virtual_imu_real_definition"),
        "--output_dir",
        str(base_output),
        "--cache_dir",
        str(PROJECT2_ROOT / "training_outputs" / "_prepared_caches"),
        "--seq_len",
        "120",
        "--stride",
        "20",
        "--seed",
        "42",
        "--stage1_label_set",
        "knee_ankle",
        "--real_split_unit",
        "trial",
        "--virtual_split_unit",
        "trial",
        "--test_real_subject",
        "P4",
        "--valid_ratio_remaining_real",
        "0.15",
        "--exclude_real_subjects",
        "P11",
        "--exclude_virtual_subjects",
        "P11",
        "--exclude_test_subject_virtual",
        "--virtual_train_only",
        "--batch_size",
        str(args.base_batch_size),
        "--max_epochs",
        str(args.max_epochs_base),
        "--patience",
        str(args.base_patience),
        "--learning_rate",
        "0.0003",
        "--weight_decay",
        "0.0001",
        "--gradient_clip_norm",
        "1.0",
        "--tcn_channels",
        "64",
        "--gru_hidden_size",
        "64",
        "--dropout",
        "0.15",
    ]
    if args.cpu:
        argv.append("--cpu")
    if args.rebuild_cache:
        argv.append("--rebuild_cache")
    return argv


def finetune_args(args: argparse.Namespace, base_output: Path, finetune_output: Path) -> list[str]:
    argv = [
        "--project_root",
        str(PROJECT2_ROOT),
        "--pretrained_dir",
        str(base_output),
        "--output_dir",
        str(finetune_output),
        "--real_data_root",
        "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
        "--virtual_data_root",
        "data/pelvis_relative_virtual_imu_real_definition",
        "--subject_id",
        "P4",
        "--p10_finetune_ratio",
        str(args.finetune_ratio),
        "--seq_len",
        "120",
        "--stride",
        "20",
        "--seed",
        "42",
        "--finetune_seed",
        "1042",
        "--finetune_train_ratio",
        "0.70",
        "--finetune_valid_ratio",
        "0.15",
        "--valid_ratio_remaining_real",
        "0.15",
        "--real_split_unit",
        "trial",
        "--virtual_split_unit",
        "trial",
        "--stage1_label_set",
        "knee_ankle",
        "--exclude_real_subjects",
        "P11",
        "--exclude_virtual_subjects",
        "P11",
        "--exclude_test_subject_virtual",
        "--include_subject_virtual_in_finetune",
        "--batch_size",
        str(args.finetune_batch_size),
        "--max_epochs",
        str(args.max_epochs_finetune),
        "--patience",
        str(args.finetune_patience),
        "--learning_rate",
        "0.0001",
        "--weight_decay",
        "0.0001",
        "--gradient_clip_norm",
        "1.0",
        "--tcn_channels",
        "64",
        "--gru_hidden_size",
        "64",
        "--dropout",
        "0.15",
    ]
    if args.cpu:
        argv.append("--cpu")
    return argv


def evaluation_args(finetune_output: Path) -> tuple[list[str], list[str], list[str]]:
    fusion_dir = finetune_output / "stage4" / "continuous_trial_weighted_fusion"
    continuous_csv = fusion_dir / "stage4_continuous_weighted_angle_predictions.csv"
    continuous_eval = [
        "--result_dir",
        str(finetune_output),
    ]
    side_metrics = [
        "--input_csv",
        str(continuous_csv),
        "--paretic_info",
        str(PROJECT2_ROOT / "data" / "Paretic_Info.csv"),
        "--output_dir",
        str(fusion_dir),
    ]
    joint_metrics = [
        "--input_csv",
        str(continuous_csv),
        "--output_dir",
        str(fusion_dir),
        "--title",
        "P4 fine-tuned Stage4 continuous weighted joint-level metrics",
    ]
    return continuous_eval, side_metrics, joint_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run base training, fine-tuning, and evaluation.")
    parser.add_argument("--run_base", action="store_true", help="Run strict P4-holdout base training.")
    parser.add_argument("--run_finetune", action="store_true", help="Run P4 fine-tuning from the base model.")
    parser.add_argument("--run_eval", action="store_true", help="Run continuous Stage4 and side/joint metrics.")
    parser.add_argument("--dry_run", action="store_true", help="Print the package-local commands without running them.")
    parser.add_argument("--base_output_dir", default=None, help="Package-relative or absolute base-output directory.")
    parser.add_argument("--finetune_output_dir", default=None, help="Package-relative or absolute fine-tune-output directory.")
    parser.add_argument("--finetune_ratio", type=float, default=1.0, help="Fraction of P4 real trials eligible for fine-tuning.")
    parser.add_argument("--max_epochs_base", type=int, default=240)
    parser.add_argument("--max_epochs_finetune", type=int, default=80)
    parser.add_argument("--base_batch_size", type=int, default=96)
    parser.add_argument("--finetune_batch_size", type=int, default=32)
    parser.add_argument("--base_patience", type=int, default=35)
    parser.add_argument("--finetune_patience", type=int, default=15)
    parser.add_argument("--cpu", action="store_true", help="Force CPU for training.")
    parser.add_argument("--rebuild_cache", action="store_true", help="Rebuild cached window datasets.")
    args = parser.parse_args()

    if not (args.all or args.run_base or args.run_finetune or args.run_eval or args.dry_run):
        parser.error("Choose --all, --run_base, --run_finetune, --run_eval, or --dry_run.")

    base_output = as_project_path(args.base_output_dir, DEFAULT_BASE_OUTPUT)
    finetune_output = as_project_path(args.finetune_output_dir, DEFAULT_FINETUNE_OUTPUT)

    run_base = args.all or args.run_base
    run_finetune = args.all or args.run_finetune
    run_eval = args.all or args.run_eval

    print("Project2 P4 holdout + fine-tuning pipeline")
    print(f"Project2 root: {PROJECT2_ROOT}")
    print(f"Base output: {base_output}")
    print(f"Fine-tune output: {finetune_output}")
    print("Base split: P4 real test, P11 excluded, P4 virtual excluded, virtual train only.")
    print(f"Fine-tune split: P4 real trial-level 70/15/15, ratio={args.finetune_ratio}, P4 virtual added to train.")

    if args.dry_run and not (run_base or run_finetune or run_eval):
        run_base = run_finetune = run_eval = True

    if run_base:
        run_script(MODEL_CODE_DIR / "run_mixed_real_virtual_s1s2_stage1234.py", base_training_args(args, base_output), args.dry_run)
    if run_finetune:
        run_script(MODEL_CODE_DIR / "finetune_p10_from_mixed_stage1234.py", finetune_args(args, base_output, finetune_output), args.dry_run)
    if run_eval:
        continuous_eval, side_metrics, joint_metrics = evaluation_args(finetune_output)
        run_script(MODEL_CODE_DIR / "evaluate_stage4_continuous_trial_fusion.py", continuous_eval, args.dry_run)
        run_script(MODEL_CODE_DIR / "compute_continuous_stage4_side_metrics.py", side_metrics, args.dry_run)
        run_script(MODEL_CODE_DIR / "compute_continuous_stage4_joint_metrics.py", joint_metrics, args.dry_run)


if __name__ == "__main__":
    main()
