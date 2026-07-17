"""Efficient Stage-3-only fine-tuning learning-rate sweep.

For a held-out participant, the matching mixed-pretrained Stage-1/2 models are
loaded once and used only for frozen inference.  Their outputs, the target
real/virtual windows, and the Stage-3 scaler are then shared across all tested
learning rates.  This preserves the original trial-level fine-tuning split
while avoiding repeated data construction and Stage-1/2 computation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from evaluate_stage4_continuous_trial_fusion import angle_metrics_flat, fuse_trial_windows
from finetune_p10_from_mixed_stage1234 import (
    instantiate_stage1,
    instantiate_stage2,
    instantiate_stage3,
    load_state,
    make_p10_trial_split,
)
from run_mixed_real_virtual_s1s2_stage1234 import (
    append_domain_flag,
    assign_real_holdout_subject_split,
    build_virtual_windows_auto,
    filter_subjects_from_domain,
    make_loaders,
    subset_window_data,
)
from run_s1s2_mocap_s3_frame_stage1234 import ROTATION_NAMES, build_window_dataset as build_real_window_dataset, train_model_seq
from run_single_gait_cycle_stage1234 import ANGLE_NAMES, Scaler, geodesic_deg, mae, predict, rmse, rot6d_to_angles, set_seed


SUBJECTS = ("P4", "P7", "P8", "P10", "P15")


def parse_list(value: str, converter: type = str) -> list[Any]:
    return [converter(part.strip()) for part in value.split(",") if part.strip()]


def lr_dir_name(lr: float) -> str:
    mantissa, exponent = f"{lr:.8e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".").replace(".", "p")
    exponent_value = int(exponent)
    exponent_text = f"m{abs(exponent_value):02d}" if exponent_value < 0 else f"p{exponent_value:02d}"
    return f"lr_{mantissa}e{exponent_text}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class PreparedSubject:
    subject: str
    pretrained_dir: Path
    out_root: Path
    ft_x3: np.ndarray
    ft_y3: np.ndarray
    ft_train_idx: np.ndarray
    ft_valid_idx: np.ndarray
    test_idx: np.ndarray
    real_pred_input_count: int
    target_data: dict[str, np.ndarray]
    target_index: pd.DataFrame
    split_index: pd.DataFrame
    split_report: pd.DataFrame
    virtual_train_windows: int
    base_train_windows: int
    device: torch.device


def prepare_subject(args: argparse.Namespace, subject: str, output_root: Path) -> PreparedSubject:
    """Build target Stage-3 inputs once, using frozen matching Stage-1/2 models."""
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    pretrained_template = Path(args.pretrained_dir_template.format(subject=subject))
    pretrained_dir = pretrained_template if pretrained_template.is_absolute() else workspace_root / pretrained_template
    checkpoints = [pretrained_dir / stage / "best_model.pt" for stage in ("stage1", "stage2", "stage3")]
    if not all(path.exists() for path in checkpoints):
        raise FileNotFoundError(f"Missing pretrained checkpoint(s) for {subject}: {pretrained_dir}")

    print(f"[{subject}] Building real windows once...", flush=True)
    real_data_all, real_index_all, _ = build_real_window_dataset(
        Path(args.real_data_root), args.seq_len, args.stride, args.seed, "trial", "knee_ankle"
    )
    split_index, split_report = make_p10_trial_split(
        real_index_all, subject, 1.0, args.finetune_train_ratio, args.finetune_valid_ratio, args.finetune_seed
    )
    target_mask = real_index_all["subject_id"].astype(str).eq(subject).to_numpy()
    target_data = subset_window_data(real_data_all, target_mask)
    target_index = split_index[split_index["subject_id"].astype(str).eq(subject)].reset_index(drop=True)

    base_real_data, base_real_index = filter_subjects_from_domain(real_data_all, real_index_all, ["P11"])
    base_real_index = assign_real_holdout_subject_split(base_real_index, subject, args.valid_ratio_remaining_real, args.seed)

    print(f"[{subject}] Building virtual windows once...", flush=True)
    virtual_data_all, virtual_index_all, _, _ = build_virtual_windows_auto(
        Path(args.virtual_data_root), args.seq_len, args.stride, args.seed, "trial", "knee_ankle"
    )
    target_virtual_mask = virtual_index_all["subject_id"].astype(str).eq(subject).to_numpy()
    target_virtual_data = subset_window_data(virtual_data_all, target_virtual_mask)
    virtual_train_windows = int(target_virtual_mask.sum())
    # The target virtual windows are auxiliary fine-tuning data only.  They are
    # excluded from the frozen pretrained domain and its scaler fitting.
    base_virtual_data, base_virtual_index = filter_subjects_from_domain(
        virtual_data_all, virtual_index_all, ["P11", subject]
    )
    base_virtual_index = base_virtual_index.copy()
    base_virtual_index["split"] = "train"

    base_real_x = append_domain_flag(base_real_data["x"], "real")
    base_virtual_x = append_domain_flag(base_virtual_data["x"], "virtual")
    base_x = np.concatenate([base_real_x, base_virtual_x], axis=0)
    base_y1 = np.concatenate([base_real_data["y1"], base_virtual_data["y1"]], axis=0)
    base_y2 = np.concatenate([base_real_data["y2"], base_virtual_data["y2"]], axis=0)
    n_base_real = len(base_real_data["sample_id"])
    base_train_idx = np.concatenate(
        [
            np.where(base_real_index["split"].to_numpy() == "train")[0],
            n_base_real + np.arange(len(base_virtual_data["sample_id"])),
        ]
    )

    target_x = append_domain_flag(target_data["x"], "real")
    target_virtual_x = append_domain_flag(target_virtual_data["x"], "virtual")
    fine_tune_split = target_index["finetune_split"].to_numpy()
    real_train_idx = np.where(fine_tune_split == "train")[0]
    valid_idx = np.where(fine_tune_split == "valid")[0]
    test_idx = np.where(fine_tune_split == "test")[0]
    if min(len(real_train_idx), len(valid_idx), len(test_idx)) == 0:
        raise RuntimeError(f"Invalid {subject} trial split: {len(real_train_idx)}/{len(valid_idx)}/{len(test_idx)}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[{subject}] Frozen Stage-1/2 inference on {device}...", flush=True)
    # Stage 1 frozen predictions.
    x_scaler1 = Scaler.fit(base_x[base_train_idx], axes=(0, 1))
    y_scaler1 = Scaler.fit(base_y1.reshape(len(base_x), -1)[base_train_idx], axes=(0,))
    base_x1 = x_scaler1.transform(base_x)
    target_x1 = x_scaler1.transform(target_x)
    target_virtual_x1 = x_scaler1.transform(target_virtual_x)
    model1 = load_state(instantiate_stage1(args), checkpoints[0], device)
    base_pred1 = y_scaler1.inverse(predict(model1, base_x1, device, args.batch_size)).reshape(len(base_x), args.seq_len, 12)
    target_pred1 = y_scaler1.inverse(predict(model1, target_x1, device, args.batch_size)).reshape(len(target_x), args.seq_len, 12)
    target_virtual_pred1 = y_scaler1.inverse(
        predict(model1, target_virtual_x1, device, args.batch_size)
    ).reshape(len(target_virtual_x), args.seq_len, 12)
    del model1, base_x1, target_x1, target_virtual_x1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 2 frozen predictions.
    base_stage2_input = np.concatenate([base_x, base_pred1], axis=-1)
    x_scaler2 = Scaler.fit(base_stage2_input[base_train_idx], axes=(0, 1))
    y_scaler2 = Scaler.fit(base_y2.reshape(len(base_x), -1)[base_train_idx], axes=(0,))
    base_x2 = x_scaler2.transform(base_stage2_input)
    target_x2 = x_scaler2.transform(np.concatenate([target_x, target_pred1], axis=-1))
    target_virtual_x2 = x_scaler2.transform(np.concatenate([target_virtual_x, target_virtual_pred1], axis=-1))
    model2 = load_state(instantiate_stage2(args), checkpoints[1], device)
    base_pred2 = y_scaler2.inverse(predict(model2, base_x2, device, args.batch_size)).reshape(len(base_x), args.seq_len, 24)
    target_pred2 = y_scaler2.inverse(predict(model2, target_x2, device, args.batch_size)).reshape(len(target_x), args.seq_len, 24)
    target_virtual_pred2 = y_scaler2.inverse(
        predict(model2, target_virtual_x2, device, args.batch_size)
    ).reshape(len(target_virtual_x), args.seq_len, 24)
    del model2, base_x2, target_x2, target_virtual_x2, base_pred1, target_pred1, target_virtual_pred1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_stage3_input = np.concatenate([base_x, base_pred2], axis=-1)
    x_scaler3 = Scaler.fit(base_stage3_input[base_train_idx], axes=(0, 1))
    target_x3 = x_scaler3.transform(np.concatenate([target_x, target_pred2], axis=-1))
    target_virtual_x3 = x_scaler3.transform(
        np.concatenate([target_virtual_x, target_virtual_pred2], axis=-1)
    )
    target_y3 = target_data["y3"].reshape(len(target_x), -1).astype(np.float32)
    target_virtual_y3 = target_virtual_data["y3"].reshape(len(target_virtual_x), -1).astype(np.float32)
    ft_x3 = np.concatenate([target_x3, target_virtual_x3], axis=0)
    ft_y3 = np.concatenate([target_y3, target_virtual_y3], axis=0)
    ft_train_idx = np.concatenate([real_train_idx, len(target_x3) + np.arange(len(target_virtual_x3))])
    del base_x, base_y1, base_y2, base_pred2, base_stage2_input, base_stage3_input
    del target_virtual_pred2, target_pred2, target_x, target_virtual_x
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return PreparedSubject(
        subject=subject,
        pretrained_dir=pretrained_dir,
        out_root=output_root / subject,
        ft_x3=ft_x3,
        ft_y3=ft_y3,
        ft_train_idx=ft_train_idx,
        ft_valid_idx=valid_idx,
        test_idx=test_idx,
        real_pred_input_count=len(target_x3),
        target_data=target_data,
        target_index=target_index,
        split_index=split_index,
        split_report=split_report,
        virtual_train_windows=virtual_train_windows,
        base_train_windows=len(base_train_idx),
        device=device,
    )


def evaluate_continuous(prepared: PreparedSubject, pred3: np.ndarray, gt3: np.ndarray, out_dir: Path) -> float:
    """Write continuous Stage-4 metrics with macro six-angle RMSE as the primary score."""
    pred_angles = rot6d_to_angles(pred3, ROTATION_NAMES)
    gt_angles = rot6d_to_angles(gt3, ROTATION_NAMES)
    target_data = prepared.target_data
    fused, trial_report = fuse_trial_windows(
        pred_angles,
        gt_angles,
        np.full((len(pred3),), "real", dtype=object),
        target_data["subject_id"].astype(str),
        target_data["trial_id"].astype(str),
        target_data["cycle_id"].astype(int),
        prepared.target_index["finetune_split"].to_numpy(),
        weight_floor=0.08,
    )
    stage4_dir = out_dir / "stage4" / "continuous_trial_weighted_fusion"
    stage4_dir.mkdir(parents=True, exist_ok=True)
    fused.to_csv(stage4_dir / "stage4_continuous_weighted_angle_predictions.csv", index=False)
    trial_report.to_csv(stage4_dir / "per_trial_metrics.csv", index=False)
    per_angle = pd.DataFrame(
        [
            {"angle": name, **angle_metrics_flat(fused[f"pred_{name}"], fused[f"gt_{name}"])}
            for name in ANGLE_NAMES
        ]
    )
    per_angle.to_csv(stage4_dir / "per_angle_metrics.csv", index=False)
    macro_rmse = float(per_angle["rmse_deg"].mean())
    pooled = angle_metrics_flat(
        np.stack([fused[f"pred_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1),
        np.stack([fused[f"gt_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1),
    )
    payload = {
        "method": "continuous trial-level reconstruction from test windows with center-weighted Hann fusion",
        "primary_metric": "arithmetic mean of six sagittal joint-angle RMSE values",
        "macro_joint_rmse_deg": macro_rmse,
        "pooled_legacy_metrics": pooled,
        "num_test_trials": int(len(trial_report)),
        "num_fused_frames": int(len(fused)),
        "angle_names": list(ANGLE_NAMES),
    }
    write_json(stage4_dir / "test_metrics.json", payload)
    return macro_rmse


def run_learning_rate(prepared: PreparedSubject, args: argparse.Namespace, learning_rate: float) -> dict[str, Any]:
    out_dir = prepared.out_root / lr_dir_name(learning_rate)
    stage3_dir = out_dir / "stage3"
    stage3_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    model3 = load_state(
        instantiate_stage3(args), prepared.pretrained_dir / "stage3" / "best_model.pt", prepared.device
    )
    train_loader, valid_loader = make_loaders(
        prepared.ft_x3, prepared.ft_y3, prepared.ft_train_idx, prepared.ft_valid_idx, args.batch_size
    )
    model3, _ = train_model_seq(
        model3,
        train_loader,
        valid_loader,
        prepared.device,
        args.seq_len,
        args.max_epochs,
        args.patience,
        learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        stage3_dir,
        loss_extra="rot6d_geo",
    )
    torch.save(model3.state_dict(), stage3_dir / "best_model.pt")
    real_x3 = prepared.ft_x3[: prepared.real_pred_input_count]
    pred3 = predict(model3, real_x3, prepared.device, args.batch_size).reshape(-1, args.seq_len, 6, 6)
    gt3 = prepared.ft_y3[: prepared.real_pred_input_count].reshape(-1, args.seq_len, 6, 6)
    geo_mean, geo_per = geodesic_deg(pred3[prepared.test_idx], gt3[prepared.test_idx])
    stage3_metrics = {
        "rot6d_rmse": rmse(pred3[prepared.test_idx], gt3[prepared.test_idx]),
        "rot6d_mae": mae(pred3[prepared.test_idx], gt3[prepared.test_idx]),
        "geodesic_error_deg": geo_mean,
        "per_joint_geodesic_error_deg": geo_per,
        "test_windows": int(len(prepared.test_idx)),
    }
    write_json(stage3_dir / "test_metrics.json", stage3_metrics)
    target_data = prepared.target_data
    np.savez_compressed(
        stage3_dir / "stage3_predictions.npz",
        pred_rot6d=pred3,
        gt_rot6d=gt3,
        domain=np.full((len(pred3),), "real"),
        sample_id=target_data["sample_id"],
        subject_id=target_data["subject_id"],
        trial_id=target_data["trial_id"],
        cycle_id=target_data["cycle_id"],
        split=prepared.target_index["finetune_split"].to_numpy(),
        rotation_joint_names=np.asarray(ROTATION_NAMES),
    )
    macro_rmse = evaluate_continuous(prepared, pred3, gt3, out_dir)
    prepared.split_index.to_csv(out_dir / "real_window_index_with_finetune_split.csv", index=False)
    prepared.split_report.to_csv(out_dir / f"{prepared.subject}_finetune_split_by_trial.csv", index=False)
    config = {
        "subject": prepared.subject,
        "pretrained_dir": str(prepared.pretrained_dir),
        "stage3_only_finetune": True,
        "stage1_stage2": "matching pretrained checkpoints reused without fine-tuning",
        "learning_rate": learning_rate,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "trial_split": {"ratio": 1.0, "train": 0.70, "valid": 0.15, "test": 0.15, "seed": args.finetune_seed},
        "target_virtual_imu": "included in Stage-3 fine-tuning train only",
        "target_virtual_train_windows": prepared.virtual_train_windows,
        "stage4_primary_metric": "mean of six continuous Hann-fused joint-angle RMSE values",
        "stage4_macro_joint_rmse_deg": macro_rmse,
    }
    write_json(out_dir / "config_used.json", config)
    if prepared.device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "subject": prepared.subject,
        "learning_rate": learning_rate,
        "output_dir": str(out_dir),
        "stage4_continuous_macro_joint_rmse_deg": macro_rmse,
        "stage3_geodesic_error_deg": geo_mean,
        "target_virtual_train_windows": prepared.virtual_train_windows,
        "real_train_windows": int(len(prepared.ft_train_idx) - prepared.virtual_train_windows),
        "valid_windows": int(len(prepared.ft_valid_idx)),
        "test_windows": int(len(prepared.test_idx)),
    }


def plot_results(summary: pd.DataFrame, output_root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    for subject, rows in summary.groupby("subject", sort=True):
        rows = rows.sort_values("learning_rate")
        ax.plot(rows["learning_rate"], rows["stage4_continuous_macro_joint_rmse_deg"], marker="o", linewidth=1.8, markersize=4.5, label=subject)
    ax.set_xscale("log")
    ax.set_xlabel("Stage 3 fine-tuning learning rate")
    ax.set_ylabel("Mean of six joint-angle RMSEs (deg)")
    ax.set_title("Stage 3-only fine-tuning: continuous Stage 4 macro RMSE")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=5, frameon=False)
    fig.savefig(output_root / "stage3only_continuous_macro_joint_rmse_vs_learning_rate.png", dpi=300)
    fig.savefig(output_root / "stage3only_continuous_macro_joint_rmse_vs_learning_rate.pdf")
    plt.close(fig)


def main() -> None:
    default_lrs = "1e-5,3e-5,5e-5,1e-4,1.5e-4,2e-4,2.5e-4,3e-4,5e-4,7.5e-4,1e-3,1.5e-3,2e-3,3e-3,5e-3,1e-2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default=",".join(SUBJECTS))
    parser.add_argument("--learning_rates", default=default_lrs)
    parser.add_argument("--output_root", default="real_results/a5_P4_P7_P8_P10_P15_stage3only_finetune_ratio1_with_virtual_lr_sweep_cached")
    parser.add_argument(
        "--pretrained_dir_template",
        default="real_results/mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
        help="Checkpoint directory template; use {subject} for the held-out participant.",
    )
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal")
    parser.add_argument("--virtual_data_root", default="data/pelvis_relative_virtual_imu_real_definition")
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finetune_seed", type=int, default=1042)
    parser.add_argument("--finetune_train_ratio", type=float, default=0.70)
    parser.add_argument("--finetune_valid_ratio", type=float, default=0.15)
    parser.add_argument("--valid_ratio_remaining_real", type=float, default=0.15)
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    subjects = parse_list(args.subjects)
    unsupported = set(subjects) - set(SUBJECTS)
    if unsupported:
        raise ValueError(f"Unsupported subjects: {sorted(unsupported)}")
    learning_rates = parse_list(args.learning_rates, float)
    package_root = Path(__file__).resolve().parents[1]
    if not Path(args.real_data_root).is_absolute():
        args.real_data_root = str(package_root / args.real_data_root)
    if not Path(args.virtual_data_root).is_absolute():
        args.virtual_data_root = str(package_root / args.virtual_data_root)
    output_root = package_root.parent / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(
        output_root / "sweep_config.json",
        {
            "subjects": subjects,
            "learning_rates": learning_rates,
            "stage3_only_finetune": True,
            "stage1_stage2": "frozen matching subject-holdout mixed-pretraining checkpoints",
            "trial_split": "whole trials, then windows enter the network",
            "target_virtual_imu": "fine-tuning train only",
            "primary_stage4_metric": "arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSEs",
        },
    )

    result_rows: list[dict[str, Any]] = []
    for subject in subjects:
        prepared = prepare_subject(args, subject, output_root)
        for lr in learning_rates:
            out_dir = prepared.out_root / lr_dir_name(lr)
            metric_path = out_dir / "stage4" / "continuous_trial_weighted_fusion" / "test_metrics.json"
            config_path = out_dir / "config_used.json"
            config_matches_lr = False
            if config_path.exists():
                saved_config = json.loads(config_path.read_text(encoding="utf-8"))
                config_matches_lr = bool(np.isclose(float(saved_config.get("learning_rate", np.nan)), lr))
            if metric_path.exists() and config_matches_lr and not args.force:
                payload = json.loads(metric_path.read_text(encoding="utf-8"))
                stage3 = json.loads((out_dir / "stage3" / "test_metrics.json").read_text(encoding="utf-8"))
                result_rows.append(
                    {
                        "subject": subject,
                        "learning_rate": lr,
                        "output_dir": str(out_dir),
                        "stage4_continuous_macro_joint_rmse_deg": payload["macro_joint_rmse_deg"],
                        "stage3_geodesic_error_deg": stage3["geodesic_error_deg"],
                        "target_virtual_train_windows": prepared.virtual_train_windows,
                        "real_train_windows": int(len(prepared.ft_train_idx) - prepared.virtual_train_windows),
                        "valid_windows": int(len(prepared.ft_valid_idx)),
                        "test_windows": int(len(prepared.test_idx)),
                    }
                )
                print(f"[resume] {subject}, lr={lr:.6g}", flush=True)
                continue
            print(f"[train] {subject}, Stage 3 only, lr={lr:.6g}", flush=True)
            result_rows.append(run_learning_rate(prepared, args, lr))

        summary = pd.DataFrame(result_rows)
        summary.to_csv(output_root / "stage3only_lr_sweep_macro_joint_rmse.csv", index=False)
        plot_results(summary, output_root)

    summary = pd.DataFrame(result_rows).sort_values(["subject", "learning_rate"])
    summary.to_csv(output_root / "stage3only_lr_sweep_macro_joint_rmse.csv", index=False)
    best = summary.loc[summary.groupby("subject")["stage4_continuous_macro_joint_rmse_deg"].idxmin()].sort_values("subject")
    best.to_csv(output_root / "best_learning_rate_by_subject.csv", index=False)
    text = ["Stage 3-only learning-rate sweep", "", "Primary metric: arithmetic mean of six continuous Stage-4 joint-angle RMSEs.", ""]
    for row in best.to_dict(orient="records"):
        text.append(f"- {row['subject']}: lr={row['learning_rate']:.6g}; RMSE={row['stage4_continuous_macro_joint_rmse_deg']:.4f} deg")
    (output_root / "stage3only_learning_rate_sweep_summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()
