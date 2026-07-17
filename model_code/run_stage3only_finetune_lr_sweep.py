"""Run a Stage-3-only fine-tuning learning-rate sweep for five held-out subjects.

Stage 1 and Stage 2 are never retrained here.  For each held-out participant,
their matching mixed-pretraining checkpoints are loaded, frozen Stage-1/2
predictions are rebuilt, and only the Stage-3 Rot6D model is fine-tuned.  The
Stage-4 primary score is the arithmetic mean of the six continuous, Hann-fused
sagittal-angle RMSE values, rather than a frame-wise pooled RMSE.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SUBJECTS = ("P4", "P7", "P8", "P10", "P15")


def parse_csv_list(value: str, converter: type = str) -> list[Any]:
    return [converter(item.strip()) for item in value.split(",") if item.strip()]


def lr_dir_name(lr: float) -> str:
    mantissa, exponent = f"{lr:.8e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".").replace(".", "p")
    exponent_value = int(exponent)
    exponent_text = f"m{abs(exponent_value):02d}" if exponent_value < 0 else f"p{exponent_value:02d}"
    return f"lr_{mantissa}e{exponent_text}"


def macro_joint_rmse(per_angle_path: Path) -> tuple[float, pd.DataFrame]:
    metrics = pd.read_csv(per_angle_path)
    required = {"angle", "rmse_deg"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"{per_angle_path} is missing columns: {sorted(required - set(metrics.columns))}")
    if len(metrics) != 6:
        raise ValueError(f"Expected six sagittal joint-angle rows in {per_angle_path}, found {len(metrics)}")
    values = metrics["rmse_deg"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite per-angle RMSE in {per_angle_path}")
    return float(np.mean(values)), metrics


def evaluate_run(python: str, evaluator: Path, result_dir: Path, log_path: Path) -> None:
    command = [python, str(evaluator), "--result_dir", str(result_dir)]
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)


def run_finetune(
    python: str,
    finetune_script: Path,
    package_root: Path,
    pretrained_dir: Path,
    result_dir: Path,
    subject: str,
    learning_rate: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    log_path: Path,
) -> None:
    command = [
        python,
        str(finetune_script),
        "--project_root",
        str(package_root),
        "--pretrained_dir",
        str(pretrained_dir),
        "--output_dir",
        str(result_dir),
        "--subject_id",
        subject,
        "--p10_finetune_ratio",
        "1.0",
        "--finetune_seed",
        "1042",
        "--finetune_train_ratio",
        "0.70",
        "--finetune_valid_ratio",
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
        "--stage3_only_finetune",
        "--learning_rate",
        str(learning_rate),
        "--max_epochs",
        str(max_epochs),
        "--patience",
        str(patience),
        "--batch_size",
        str(batch_size),
    ]
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)


def collect_completed(
    output_root: Path,
    subjects: list[str],
    learning_rates: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subject in subjects:
        for lr in learning_rates:
            run_dir = output_root / subject / lr_dir_name(lr)
            per_angle_path = run_dir / "stage4" / "continuous_trial_weighted_fusion" / "per_angle_metrics.csv"
            config_path = run_dir / "config_used.json"
            metrics_path = run_dir / "stage3" / "test_metrics.json"
            if not (per_angle_path.exists() and config_path.exists() and metrics_path.exists()):
                continue
            macro_rmse, metrics = macro_joint_rmse(per_angle_path)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            stage3 = json.loads(metrics_path.read_text(encoding="utf-8"))
            for _, metric in metrics.iterrows():
                rows.append(
                    {
                        "subject": subject,
                        "learning_rate": lr,
                        "output_dir": str(run_dir),
                        "stage4_continuous_macro_joint_rmse_deg": macro_rmse,
                        "angle": str(metric["angle"]),
                        "angle_rmse_deg": float(metric["rmse_deg"]),
                        "stage3_geodesic_error_deg": float(stage3["geodesic_error_deg"]),
                        "fine_tune_real_train_windows": int(config["finetune_train_windows"]),
                        "fine_tune_virtual_train_windows": int(config["subject_virtual_finetune_train_windows"]),
                        "fine_tune_valid_windows": int(config["finetune_valid_windows"]),
                        "fine_tune_test_windows": int(config["finetune_test_windows"]),
                    }
                )
    return pd.DataFrame(rows)


def write_outputs(output_root: Path, metrics: pd.DataFrame, subjects: list[str]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    detailed_path = output_root / "stage3only_lr_sweep_per_angle_metrics.csv"
    metrics.to_csv(detailed_path, index=False)
    if metrics.empty:
        return

    summary = (
        metrics.groupby(["subject", "learning_rate", "output_dir"], as_index=False)
        .agg(
            stage4_continuous_macro_joint_rmse_deg=("stage4_continuous_macro_joint_rmse_deg", "first"),
            stage3_geodesic_error_deg=("stage3_geodesic_error_deg", "first"),
            fine_tune_real_train_windows=("fine_tune_real_train_windows", "first"),
            fine_tune_virtual_train_windows=("fine_tune_virtual_train_windows", "first"),
            fine_tune_valid_windows=("fine_tune_valid_windows", "first"),
            fine_tune_test_windows=("fine_tune_test_windows", "first"),
        )
        .sort_values(["subject", "learning_rate"])
    )
    summary.to_csv(output_root / "stage3only_lr_sweep_macro_joint_rmse.csv", index=False)

    best = summary.loc[summary.groupby("subject")["stage4_continuous_macro_joint_rmse_deg"].idxmin()].sort_values("subject")
    best.to_csv(output_root / "best_learning_rate_by_subject.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    for subject in subjects:
        rows = summary[summary["subject"] == subject].sort_values("learning_rate")
        if rows.empty:
            continue
        ax.plot(
            rows["learning_rate"],
            rows["stage4_continuous_macro_joint_rmse_deg"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label=subject,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Stage 3 fine-tuning learning rate")
    ax.set_ylabel("Mean of six joint-angle RMSEs (deg)")
    ax.set_title("Stage 3-only fine-tuning: continuous Stage 4 macro RMSE")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=5, frameon=False)
    fig.savefig(output_root / "stage3only_continuous_macro_joint_rmse_vs_learning_rate.png", dpi=300)
    fig.savefig(output_root / "stage3only_continuous_macro_joint_rmse_vs_learning_rate.pdf")
    plt.close(fig)

    lines = [
        "Stage 3-only fine-tuning learning-rate sweep",
        "",
        "Primary Stage-4 score: arithmetic mean of the six continuous Hann-fused sagittal-angle RMSE values.",
        "Stage 1 and Stage 2 are loaded from the matching subject-holdout mixed-pretraining checkpoint and are not fine-tuned.",
        "",
        "Best learning rate by subject:",
    ]
    for row in best.to_dict(orient="records"):
        lines.append(
            f"- {row['subject']}: lr={row['learning_rate']:.6g}, "
            f"macro joint RMSE={row['stage4_continuous_macro_joint_rmse_deg']:.4f} deg, "
            f"Stage3 geodesic={row['stage3_geodesic_error_deg']:.4f} deg"
        )
    (output_root / "stage3only_learning_rate_sweep_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    default_lrs = "1e-5,3e-5,5e-5,1e-4,1.5e-4,2e-4,2.5e-4,3e-4,5e-4,7.5e-4,1e-3,1.5e-3,2e-3,3e-3,5e-3,1e-2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default=",".join(SUBJECTS))
    parser.add_argument("--learning_rates", default=default_lrs)
    parser.add_argument(
        "--output_root",
        default="real_results/a4_P4_P7_P8_P10_P15_stage3only_finetune_ratio1_with_virtual_lr_sweep_comparison",
    )
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Rerun completed subject/learning-rate combinations.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    subjects = parse_csv_list(args.subjects)
    unknown = set(subjects) - set(SUBJECTS)
    if unknown:
        raise ValueError(f"Unsupported subjects: {sorted(unknown)}")
    learning_rates = parse_csv_list(args.learning_rates, float)
    if not learning_rates or any(lr <= 0 for lr in learning_rates):
        raise ValueError("learning_rates must contain positive values")

    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = workspace_root / output_root
    finetune_script = package_root / "model_code" / "finetune_p10_from_mixed_stage1234.py"
    evaluator = package_root / "model_code" / "evaluate_stage4_continuous_trial_fusion.py"

    config = {
        "subjects": subjects,
        "learning_rates": learning_rates,
        "fine_tune_ratio": 1.0,
        "fine_tune_split": {"unit": "trial", "train": 0.70, "valid": 0.15, "test": 0.15, "seed": 1042},
        "stage3_only_finetune": True,
        "frozen_stage1_stage2": True,
        "subject_virtual_imu": "included in fine-tuning train only",
        "primary_stage4_metric": "arithmetic mean of six continuous Hann-fused sagittal-angle RMSE values",
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "sweep_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for subject in subjects:
        pretrained_dir = workspace_root / "real_results" / f"mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240"
        if not (pretrained_dir / "stage1" / "best_model.pt").exists() or not (pretrained_dir / "stage2" / "best_model.pt").exists() or not (pretrained_dir / "stage3" / "best_model.pt").exists():
            raise FileNotFoundError(f"Missing pretrained Stage 1/2/3 checkpoints: {pretrained_dir}")
        for lr in learning_rates:
            run_dir = output_root / subject / lr_dir_name(lr)
            per_angle_path = run_dir / "stage4" / "continuous_trial_weighted_fusion" / "per_angle_metrics.csv"
            log_path = run_dir / "run.log"
            if per_angle_path.exists() and not args.force:
                print(f"[resume] {subject} lr={lr:.6g}: existing result")
                continue
            print(f"[run] {subject} lr={lr:.6g} -> {run_dir}", flush=True)
            if args.dry_run:
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            run_finetune(
                sys.executable,
                finetune_script,
                package_root,
                pretrained_dir,
                run_dir,
                subject,
                lr,
                args.max_epochs,
                args.patience,
                args.batch_size,
                log_path,
            )
            evaluate_run(sys.executable, evaluator, run_dir, log_path)
            macro_joint_rmse(per_angle_path)

    metrics = collect_completed(output_root, subjects, learning_rates)
    write_outputs(output_root, metrics, subjects)
    print(f"Completed metrics: {len(metrics) // 6} subject/LR combinations")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()
