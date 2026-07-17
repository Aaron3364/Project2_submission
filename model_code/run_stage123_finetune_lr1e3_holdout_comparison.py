"""Fine-tune all three stages for the A7 held-out-subject protocol.

This is the full Stage-1--3 counterpart to
``a7_P1P17_holdout_stage3only_finetune_lr1e3_ratio1_with_subject_virtual_summary``.
It keeps the trial-level 70/15/15 split, seed, target virtual-IMU training
assistance, pretrained subject-holdout checkpoints, and Stage-4 continuous
Hann-fused six-angle macro metrics unchanged.  The only intervention is that
Stage 1 and Stage 2 are updated together with Stage 3 during fine-tuning.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SUBJECTS = ("P1", "P4", "P6", "P7", "P8", "P10", "P15", "P17")


def parse_subjects(value: str) -> list[str]:
    subjects = [item.strip() for item in value.split(",") if item.strip()]
    unknown = set(subjects) - set(SUBJECTS)
    if unknown:
        raise ValueError(f"Unsupported subjects: {sorted(unknown)}")
    return subjects


def run_command(command: list[str], log_path: Path) -> None:
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)


def append_command(command: list[str], log_path: Path) -> None:
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)


def macro_metrics(per_angle_path: Path) -> tuple[float, float, pd.DataFrame]:
    metrics = pd.read_csv(per_angle_path)
    required = {"angle", "rmse_deg"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"{per_angle_path} lacks {sorted(required - set(metrics.columns))}")
    pcc_column = "pcc" if "pcc" in metrics.columns else "pearson_r"
    if pcc_column not in metrics.columns:
        raise ValueError(f"{per_angle_path} lacks a Pearson-correlation column ('pcc' or 'pearson_r')")
    if len(metrics) != 6:
        raise ValueError(f"Expected six sagittal-angle rows in {per_angle_path}, found {len(metrics)}")
    rmse = metrics["rmse_deg"].to_numpy(dtype=float)
    pcc = metrics[pcc_column].to_numpy(dtype=float)
    if not np.isfinite(rmse).all() or not np.isfinite(pcc).all():
        raise ValueError(f"Non-finite Stage-4 per-angle metric in {per_angle_path}")
    return float(rmse.mean()), float(pcc.mean()), metrics


def collect_rows(output_root: Path, subjects: list[str], learning_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows: list[dict[str, object]] = []
    angle_rows: list[dict[str, object]] = []
    for subject in subjects:
        run_dir = output_root / subject
        metric_path = run_dir / "stage4" / "continuous_trial_weighted_fusion" / "per_angle_metrics.csv"
        config_path = run_dir / "config_used.json"
        if not (metric_path.is_file() and config_path.is_file()):
            continue
        macro_rmse, macro_pcc, metrics = macro_metrics(metric_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        split_path = run_dir / f"{subject}_finetune_split_by_trial.csv"
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing trial split report: {split_path}")
        split_report = pd.read_csv(split_path)
        test_trial_count = int((split_report["finetune_split"] == "test").sum())
        overall_rows.append(
            {
                "subject": subject,
                "learning_rate": learning_rate,
                "macro_6angle_rmse_deg": macro_rmse,
                "macro_6angle_pcc": macro_pcc,
                "test_trials": test_trial_count,
                "real_train_windows": int(config["finetune_train_windows"]),
                "virtual_train_windows": int(config["subject_virtual_finetune_train_windows"]),
                "valid_windows": int(config["finetune_valid_windows"]),
                "test_windows": int(config["finetune_test_windows"]),
            }
        )
        for row in metrics.to_dict(orient="records"):
            angle_rows.append({"subject": subject, "learning_rate": learning_rate, **row})
    return pd.DataFrame(overall_rows), pd.DataFrame(angle_rows)


def compare_to_a7(workspace_root: Path, overall: pd.DataFrame, output_root: Path) -> None:
    a7_path = (
        workspace_root
        / "real_results"
        / "a7_P1P17_holdout_stage3only_finetune_lr1e3_ratio1_with_subject_virtual_summary"
        / "subject_overall_metrics_macro6.csv"
    )
    baseline = pd.read_csv(a7_path).rename(
        columns={
            "macro_6angle_rmse_deg": "a7_stage3only_macro_rmse_deg",
            "macro_6angle_pcc": "a7_stage3only_macro_pcc",
        }
    )
    full = overall.rename(
        columns={
            "macro_6angle_rmse_deg": "a8_stage123_macro_rmse_deg",
            "macro_6angle_pcc": "a8_stage123_macro_pcc",
        }
    )
    columns = ["subject", "a8_stage123_macro_rmse_deg", "a8_stage123_macro_pcc"]
    comparison = baseline.merge(full[columns], on="subject", how="inner")
    comparison["rmse_change_a8_minus_a7_deg"] = (
        comparison["a8_stage123_macro_rmse_deg"] - comparison["a7_stage3only_macro_rmse_deg"]
    )
    comparison["pcc_change_a8_minus_a7"] = comparison["a8_stage123_macro_pcc"] - comparison["a7_stage3only_macro_pcc"]
    comparison.to_csv(output_root / "comparison_a7_stage3only_vs_a8_stage123.csv", index=False)


def write_summary(output_root: Path, overall: pd.DataFrame, learning_rate: float) -> None:
    if overall.empty:
        return
    lines = [
        "A8 full Stage-1--3 fine-tuning summary (A7 comparison)",
        "",
        "Protocol: same patient-specific mixed-pretraining checkpoints and same trial-level 70/15/15 split as A7.",
        "All Stage 1, Stage 2, and Stage 3 weights are fine-tuned at learning_rate=1e-3.",
        "Target-subject virtual IMU windows are added to the fine-tuning training set only; validation and testing use real IMU trials only.",
        "Primary Stage-4 metrics: arithmetic mean across six continuous Hann-fused sagittal hip/knee/ankle RMSEs and PCCs.",
        "",
        f"Participants: {', '.join(overall['subject'])}",
        f"Mean macro RMSE: {overall['macro_6angle_rmse_deg'].mean():.4f} deg",
        f"Mean macro PCC: {overall['macro_6angle_pcc'].mean():.4f}",
        "",
        "Per-subject macro results:",
    ]
    for row in overall.itertuples(index=False):
        lines.append(
            f"- {row.subject}: RMSE={row.macro_6angle_rmse_deg:.4f} deg, PCC={row.macro_6angle_pcc:.4f}"
        )
    (output_root / "summary_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default=",".join(SUBJECTS))
    parser.add_argument(
        "--output_root",
        default="real_results/a8_P1P17_holdout_stage123_finetune_lr1e3_ratio1_with_subject_virtual_summary",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    subjects = parse_subjects(args.subjects)
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = workspace_root / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    finetune_script = package_root / "model_code" / "finetune_p10_from_mixed_stage1234.py"
    evaluator = package_root / "model_code" / "evaluate_stage4_continuous_trial_fusion.py"

    config = {
        "subjects": subjects,
        "learning_rate": args.learning_rate,
        "fine_tune_ratio": 1.0,
        "fine_tune_split": {"unit": "trial", "train": 0.70, "valid": 0.15, "test": 0.15, "seed": 1042},
        "stage1_stage2_stage3_finetune": True,
        "stage3_only_finetune": False,
        "target_subject_virtual_imu": "included in fine-tuning training only",
        "excluded_subject": "P11",
        "primary_stage4_metric": "macro mean of six continuous Hann-fused sagittal-angle RMSE/PCC values",
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
    }
    (output_root / "sweep_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for subject in subjects:
        pretrained_dir = workspace_root / "real_results" / f"mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240"
        checkpoints = [pretrained_dir / stage / "best_model.pt" for stage in ("stage1", "stage2", "stage3")]
        if not all(path.is_file() for path in checkpoints):
            raise FileNotFoundError(f"Missing pretrained checkpoint(s): {pretrained_dir}")
        run_dir = output_root / subject
        metric_path = run_dir / "stage4" / "continuous_trial_weighted_fusion" / "per_angle_metrics.csv"
        if metric_path.is_file() and not args.force:
            print(f"[resume] {subject}: existing result")
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "run.log"
        print(f"[run] {subject}: fine-tuning Stage 1--3", flush=True)
        command = [
            sys.executable, str(finetune_script),
            "--project_root", str(package_root),
            "--pretrained_dir", str(pretrained_dir),
            "--output_dir", str(run_dir),
            "--subject_id", subject,
            "--p10_finetune_ratio", "1.0",
            "--finetune_seed", "1042",
            "--finetune_train_ratio", "0.70",
            "--finetune_valid_ratio", "0.15",
            "--real_split_unit", "trial",
            "--virtual_split_unit", "trial",
            "--stage1_label_set", "knee_ankle",
            "--exclude_real_subjects", "P11",
            "--exclude_virtual_subjects", "P11",
            "--exclude_test_subject_virtual",
            "--include_subject_virtual_in_finetune",
            "--learning_rate", str(args.learning_rate),
            "--max_epochs", str(args.max_epochs),
            "--patience", str(args.patience),
            "--batch_size", str(args.batch_size),
        ]
        run_command(command, log_path)
        append_command([sys.executable, str(evaluator), "--result_dir", str(run_dir)], log_path)
        macro_metrics(metric_path)

    overall, angles = collect_rows(output_root, subjects, args.learning_rate)
    overall.to_csv(output_root / "subject_overall_metrics_macro6.csv", index=False)
    angles.to_csv(output_root / "per_angle_metrics_macro6.csv", index=False)
    compare_to_a7(workspace_root, overall, output_root)
    write_summary(output_root, overall, args.learning_rate)
    print(f"Completed participants: {len(overall)}/{len(subjects)}")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()
