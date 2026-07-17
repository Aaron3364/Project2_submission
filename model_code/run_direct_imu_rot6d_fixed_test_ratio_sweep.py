"""C3 direct IMU-to-Rot6D fine-tuning data-size sweep with fixed test trials.

The direct model maps 26D domain-aware two-shank IMU features directly to six
6D joint-relative rotations.  It reuses the existing C3 mixed-pretraining
checkpoint for each target subject, skips Stage 1/2 completely, and fine-tunes
only the direct rotation model.  Target virtual IMU windows remain auxiliary
fine-tuning training data, matching C3.  At lower data ratios, real test trials
are held fixed to the corresponding B3 ratio=1.0 test trials.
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

from run_direct_imu_rot6d_holdout_finetune import DIRECT_INPUT_DIM, instantiate_direct_model
from run_mixed_real_virtual_s1s2_stage1234 import (
    append_domain_flag,
    assign_real_holdout_subject_split,
    build_virtual_windows_auto,
    filter_subjects_from_domain,
    make_loaders,
    subset_window_data,
)
from run_s1s2_mocap_s3_frame_stage1234 import ROTATION_NAMES, build_window_dataset as build_real_window_dataset, train_model_seq
from run_single_gait_cycle_stage1234 import geodesic_deg, mae, predict, rmse, set_seed
from run_stage3only_fixed_test_ratio_sweep import (
    RATIOS,
    SEEDS,
    SUBJECTS,
    evaluate_fixed_test,
    fixed_test_trials,
    indices_for_run,
    ratio_label,
    source_run_dir,
)
from run_stage3only_lr_sweep_cached import Scaler


@dataclass
class PreparedDirectSubject:
    subject: str
    pretrained_dir: Path
    ft_x: np.ndarray
    ft_y: np.ndarray
    target_data: dict[str, np.ndarray]
    target_index: pd.DataFrame
    virtual_train_windows: int
    base_scaler_train_windows: int
    device: torch.device


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_subject(args: argparse.Namespace, subject: str) -> PreparedDirectSubject:
    """Construct direct-model inputs once for every ratio/seed of one subject."""
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    pretrained_template = Path(args.pretrained_dir_template.format(subject=subject))
    pretrained_dir = pretrained_template if pretrained_template.is_absolute() else workspace_root / pretrained_template
    checkpoint = pretrained_dir / "stage3" / "best_model.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing reusable C3 direct checkpoint: {checkpoint}")

    print(f"[{subject}] Building direct IMU-to-Rot6D inputs once...", flush=True)
    real_data_all, real_index_all, _ = build_real_window_dataset(
        Path(args.real_data_root), args.seq_len, args.stride, args.seed, "trial", "knee_ankle"
    )
    virtual_data_all, virtual_index_all, _, _ = build_virtual_windows_auto(
        Path(args.virtual_data_root), args.seq_len, args.stride, args.seed, "trial", "knee_ankle"
    )

    # Reconstruct C3's fine-tuning scaler: remaining real training windows
    # plus all non-P11 virtual windows, including target-subject virtual data.
    base_real_data, base_real_index = filter_subjects_from_domain(real_data_all, real_index_all, ["P11"])
    base_real_index = assign_real_holdout_subject_split(
        base_real_index, subject, args.valid_ratio_remaining_real, args.seed
    )
    base_real_train_idx = np.where(base_real_index["split"].to_numpy() == "train")[0]
    scaler_virtual_data, scaler_virtual_index = filter_subjects_from_domain(
        virtual_data_all, virtual_index_all, ["P11"]
    )
    if len(base_real_train_idx) == 0 or len(scaler_virtual_data["sample_id"]) == 0:
        raise RuntimeError(f"Invalid C3 scaler source for {subject}")

    scaler_real_x = append_domain_flag(base_real_data["x"], "real")
    scaler_virtual_x = append_domain_flag(scaler_virtual_data["x"], "virtual")
    scaler_x = np.concatenate([scaler_real_x, scaler_virtual_x], axis=0)
    scaler_train_idx = np.concatenate(
        [base_real_train_idx, len(base_real_data["sample_id"]) + np.arange(len(scaler_virtual_data["sample_id"]))]
    )
    x_scaler = Scaler.fit(scaler_x[scaler_train_idx], axes=(0, 1))

    target_mask = real_index_all["subject_id"].astype(str).eq(subject).to_numpy()
    target_data = subset_window_data(real_data_all, target_mask)
    target_index = real_index_all.loc[target_mask].reset_index(drop=True)
    target_virtual_mask = scaler_virtual_index["subject_id"].astype(str).eq(subject).to_numpy()
    target_virtual_data = subset_window_data(scaler_virtual_data, target_virtual_mask)
    if not len(target_data["sample_id"]) or not len(target_virtual_data["sample_id"]):
        raise RuntimeError(f"Missing target real or virtual direct-model windows for {subject}")

    target_x = x_scaler.transform(append_domain_flag(target_data["x"], "real"))
    target_virtual_x = x_scaler.transform(append_domain_flag(target_virtual_data["x"], "virtual"))
    target_y = target_data["y3"].reshape(len(target_data["sample_id"]), -1).astype(np.float32)
    target_virtual_y = target_virtual_data["y3"].reshape(len(target_virtual_data["sample_id"]), -1).astype(np.float32)
    ft_x = np.concatenate([target_x, target_virtual_x], axis=0).astype(np.float32)
    ft_y = np.concatenate([target_y, target_virtual_y], axis=0).astype(np.float32)
    if ft_x.shape[1:] != (args.seq_len, DIRECT_INPUT_DIM) or ft_y.shape[-1] != args.seq_len * 36:
        raise AssertionError(f"Expected [N,{args.seq_len},26] -> [N,{args.seq_len}*36], got {ft_x.shape} -> {ft_y.shape}")

    return PreparedDirectSubject(
        subject=subject,
        pretrained_dir=pretrained_dir,
        ft_x=ft_x,
        ft_y=ft_y,
        target_data=target_data,
        target_index=target_index,
        virtual_train_windows=int(len(target_virtual_data["sample_id"])),
        base_scaler_train_windows=int(len(scaler_train_idx)),
        device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu"),
    )


def run_one(
    prepared: PreparedDirectSubject,
    args: argparse.Namespace,
    subject: str,
    ratio: float,
    split_seed: int,
    fixed_trials: set[str],
    workspace_root: Path,
    output_root: Path,
    source_split_root: Path | None,
) -> dict[str, Any]:
    source_dir = source_run_dir(workspace_root, subject, ratio, split_seed, source_split_root)
    source_split = source_dir / f"{subject}_finetune_split_by_trial.csv"
    if not source_split.exists():
        raise FileNotFoundError(f"Source split not found: {source_split}")
    real_train_idx, valid_idx, test_idx, metadata = indices_for_run(prepared, source_split, fixed_trials)
    n_real = len(prepared.target_data["sample_id"])
    train_idx = np.concatenate([real_train_idx, n_real + np.arange(prepared.virtual_train_windows)])

    out_dir = output_root / "runs" / subject / f"{ratio_label(ratio)}_seed{split_seed}"
    stage3_dir = out_dir / "stage3"
    stage3_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    model = instantiate_direct_model(args)
    model.load_state_dict(torch.load(prepared.pretrained_dir / "stage3" / "best_model.pt", map_location=prepared.device))
    loader_train, loader_valid = make_loaders(prepared.ft_x, prepared.ft_y, train_idx, valid_idx, args.batch_size)
    model, _ = train_model_seq(
        model,
        loader_train,
        loader_valid,
        prepared.device,
        args.seq_len,
        args.max_epochs,
        args.patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        stage3_dir,
        loss_extra="rot6d_geo",
    )
    torch.save(model.state_dict(), stage3_dir / "best_model.pt")
    pred3 = predict(model, prepared.ft_x[:n_real], prepared.device, args.batch_size).reshape(-1, args.seq_len, 6, 6)
    gt3 = prepared.ft_y[:n_real].reshape(-1, args.seq_len, 6, 6)
    geo_mean, geo_per = geodesic_deg(pred3[test_idx], gt3[test_idx])
    write_json(
        stage3_dir / "test_metrics.json",
        {
            "rot6d_rmse": rmse(pred3[test_idx], gt3[test_idx]),
            "rot6d_mae": mae(pred3[test_idx], gt3[test_idx]),
            "geodesic_error_deg": geo_mean,
            "per_joint_geodesic_error_deg": geo_per,
            "test_windows": int(len(test_idx)),
        },
    )
    np.savez_compressed(
        stage3_dir / "stage3_predictions.npz",
        pred_rot6d=pred3,
        gt_rot6d=gt3,
        domain=np.full((len(pred3),), "real"),
        sample_id=prepared.target_data["sample_id"],
        subject_id=prepared.target_data["subject_id"],
        trial_id=prepared.target_data["trial_id"],
        cycle_id=prepared.target_data["cycle_id"],
        split=metadata["fixed_testset_split"].to_numpy(),
        rotation_joint_names=np.asarray(ROTATION_NAMES),
    )
    macro_rmse, _, trial_report = evaluate_fixed_test(
        prepared, pred3, gt3, metadata["fixed_testset_split"].to_numpy(), out_dir
    )
    metadata.to_csv(out_dir / "real_window_index_fixed_testset_split.csv", index=False)
    config = {
        "subject_id": subject,
        "finetune_rate": ratio,
        "finetune_seed": split_seed,
        "learning_rate": args.learning_rate,
        "direct_imu_to_rot6d": True,
        "stage1_skipped": True,
        "stage2_skipped": True,
        "pretrained_dir": str(prepared.pretrained_dir),
        "source_full_stage123_split": str(source_split),
        "fixed_test_trials": sorted(fixed_trials),
        "real_train_windows": int(len(real_train_idx)),
        "virtual_train_windows": prepared.virtual_train_windows,
        "valid_windows": int(len(valid_idx)),
        "fixed_test_windows": int(len(test_idx)),
        "base_scaler_train_windows": prepared.base_scaler_train_windows,
        "stage4_primary_metric": "arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values",
        "stage4_macro_joint_rmse_deg": macro_rmse,
    }
    write_json(out_dir / "config_used.json", config)
    if prepared.device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "subject_id": subject,
        "finetune_rate": ratio,
        "finetune_seed": split_seed,
        "fixed_test_trials": ";".join(sorted(fixed_trials)),
        "macro_6angle_rmse_deg": macro_rmse,
        "stage3_geodesic_error_deg": geo_mean,
        "real_train_windows": int(len(real_train_idx)),
        "virtual_train_windows": prepared.virtual_train_windows,
        "valid_windows": int(len(valid_idx)),
        "fixed_test_windows": int(len(test_idx)),
        "num_test_trials": int(len(trial_report)),
        "output_dir": str(out_dir),
    }


def write_summary(root: Path, runs: pd.DataFrame, skipped: pd.DataFrame) -> None:
    runs.to_csv(root / "per_run_fixed_ratio100_testset_direct_macro_6angle_rmse.csv", index=False)
    mean = (
        runs.groupby(["subject_id", "finetune_rate"], as_index=False)
        .agg(
            macro_6angle_rmse_mean_deg=("macro_6angle_rmse_deg", "mean"),
            macro_6angle_rmse_std_deg=("macro_6angle_rmse_deg", "std"),
            n_runs=("macro_6angle_rmse_deg", "count"),
        )
        .sort_values(["subject_id", "finetune_rate"])
    )
    mean.to_csv(root / "mean_fixed_ratio100_testset_direct_macro_6angle_rmse.csv", index=False)
    cross_subject = (
        mean.groupby("finetune_rate", as_index=False)
        .agg(
            mean_macro_6angle_rmse_deg=("macro_6angle_rmse_mean_deg", "mean"),
            subject_count=("subject_id", "count"),
        )
        .sort_values("finetune_rate")
    )
    cross_subject.to_csv(root / "cross_subject_fixed_ratio100_testset_direct_macro_6angle_rmse.csv", index=False)
    skipped.to_csv(root / "skipped_fixed_ratio100_testset_direct_stage3only.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    for subject, frame in mean.groupby("subject_id", sort=True):
        frame = frame.sort_values("finetune_rate")
        ax.plot(frame["finetune_rate"], frame["macro_6angle_rmse_mean_deg"], marker="o", linewidth=1.8, markersize=4.5, label=subject)
    ax.set_xlabel("Fine-tuning data ratio")
    ax.set_ylabel("Mean of six joint-angle RMSEs (deg)")
    ax.set_title("C3 direct IMU-to-Rot6D fine-tuning with fixed test trials")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=5, frameon=False)
    fig.savefig(root / "direct_imu_rot6d_macro_rmse_vs_finetune_rate.png", dpi=300)
    fig.savefig(root / "direct_imu_rot6d_macro_rmse_vs_finetune_rate.pdf")
    plt.close(fig)

    lines = [
        "C3 direct IMU-to-Rot6D Stage-3-only fine-tuning data-size sweep",
        "",
        "Stage 1 and Stage 2 are skipped.",
        "Each direct IMU-to-Rot6D model is initialized from the matching reusable C3 mixed-pretraining checkpoint.",
        "Target virtual IMU windows are auxiliary fine-tuning training data only; validation and testing use real IMU trials only.",
        "For each subject/seed, ratio=1.0 real test trials are fixed for all ratios.",
        "Primary Stage-4 metric: arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values.",
        "",
        "Cross-subject mean macro RMSE by ratio:",
        cross_subject.to_string(index=False),
    ]
    if not skipped.empty:
        lines.extend(["", "Skipped runs:", skipped.to_string(index=False)])
    (root / "direct_fixed_ratio100_testset_finetune_rate_sweep_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default=",".join(SUBJECTS))
    parser.add_argument("--ratios", default=",".join(str(value) for value in RATIOS))
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--output_root", default="real_results/c5_direct_imu_rot6d_stage3only_finetune_lr1e3_with_subject_virtual_datasize_sweep_fixed_ratio100_testset")
    parser.add_argument(
        "--pretrained_dir_template",
        default="real_results/c3_direct_imu_rot6d_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
        help="Checkpoint directory template for matching direct IMU-to-Rot6D pretraining.",
    )
    parser.add_argument("--fixed_test_table", default="real_results/b3_P4_P7_P8_P10_P15_stage3only_finetune_lr1e3_with_subject_virtual_finetune_rate_sweep_fixed_ratio100_testset/fixed_ratio100_test_trials_by_subject_seed.csv")
    parser.add_argument(
        "--source_split_root",
        default="",
        help="Optional packaged directory containing original trial-split CSV files.",
    )
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal")
    parser.add_argument("--virtual_data_root", default="data/pelvis_relative_virtual_imu_real_definition")
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid_ratio_remaining_real", type=float, default=0.15)
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    subjects = [value.strip() for value in args.subjects.split(",") if value.strip()]
    ratios = [float(value) for value in args.ratios.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if set(subjects) - set(SUBJECTS):
        raise ValueError(f"Unsupported subjects: {sorted(set(subjects) - set(SUBJECTS))}")
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    for name in ("real_data_root", "virtual_data_root"):
        path = Path(getattr(args, name))
        setattr(args, name, str(path if path.is_absolute() else package_root / path))
    root = workspace_root / args.output_root
    root.mkdir(parents=True, exist_ok=True)
    fixed_table = pd.read_csv(workspace_root / args.fixed_test_table)
    source_split_root = Path(args.source_split_root) if args.source_split_root else None
    if source_split_root is not None and not source_split_root.is_absolute():
        source_split_root = workspace_root / source_split_root
    fixed_table.to_csv(root / "fixed_ratio100_test_trials_by_subject_seed.csv", index=False)
    write_json(
        root / "sweep_config.json",
        {
            "subjects": subjects,
            "ratios": ratios,
            "seeds": seeds,
            "learning_rate": args.learning_rate,
            "architecture": "direct domain-aware IMU 26D to six Rot6D outputs; Stage 1/2 skipped",
            "pretrained_checkpoints": "matching C3 direct mixed-pretraining checkpoints",
            "target_virtual_assistance": "all target virtual windows appended to each fine-tuning train set",
            "trial_split_source": "B3 original full Stage-1--3 data-ratio splits",
            "test_trials": "fixed B3 ratio=1.0 real test trials for the same participant and seed",
            "primary_stage4_metric": "arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values",
        },
    )

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for subject in subjects:
        prepared = prepare_subject(args, subject)
        for ratio in ratios:
            for split_seed in seeds:
                out_dir = root / "runs" / subject / f"{ratio_label(ratio)}_seed{split_seed}"
                metric_path = out_dir / "stage4" / "continuous_trial_weighted_fusion" / "test_metrics.json"
                if metric_path.exists() and not args.force:
                    config = json.loads((out_dir / "config_used.json").read_text(encoding="utf-8"))
                    rows.append(
                        {
                            "subject_id": subject,
                            "finetune_rate": ratio,
                            "finetune_seed": split_seed,
                            "fixed_test_trials": ";".join(config["fixed_test_trials"]),
                            "macro_6angle_rmse_deg": config["stage4_macro_joint_rmse_deg"],
                            "stage3_geodesic_error_deg": json.loads((out_dir / "stage3" / "test_metrics.json").read_text()) ["geodesic_error_deg"],
                            "real_train_windows": config["real_train_windows"],
                            "virtual_train_windows": config["virtual_train_windows"],
                            "valid_windows": config["valid_windows"],
                            "fixed_test_windows": config["fixed_test_windows"],
                            "num_test_trials": len(config["fixed_test_trials"]),
                            "output_dir": str(out_dir),
                        }
                    )
                    print(f"[resume] {subject} ratio={ratio:.1f} seed={split_seed}", flush=True)
                    continue
                source_split = source_run_dir(
                    workspace_root, subject, ratio, split_seed, source_split_root
                ) / f"{subject}_finetune_split_by_trial.csv"
                if not source_split.exists():
                    skipped.append({"subject_id": subject, "finetune_rate": ratio, "finetune_seed": split_seed, "reason": "source_split_missing"})
                    print(f"[skip] {subject} ratio={ratio:.1f} seed={split_seed}: source split missing", flush=True)
                    continue
                print(f"[train] {subject} ratio={ratio:.1f} seed={split_seed}", flush=True)
                try:
                    fixed_trials = fixed_test_trials(fixed_table, subject, split_seed)
                    rows.append(
                        run_one(
                            prepared,
                            args,
                            subject,
                            ratio,
                            split_seed,
                            fixed_trials,
                            workspace_root,
                            root,
                            source_split_root,
                        )
                    )
                except RuntimeError as exc:
                    skipped.append({"subject_id": subject, "finetune_rate": ratio, "finetune_seed": split_seed, "reason": str(exc)})
                    print(f"[skip] {subject} ratio={ratio:.1f} seed={split_seed}: {exc}", flush=True)
        if rows:
            write_summary(root, pd.DataFrame(rows), pd.DataFrame(skipped))

    if not rows:
        raise RuntimeError("No runs completed.")
    write_summary(root, pd.DataFrame(rows), pd.DataFrame(skipped))
    print(f"Output: {root}")


if __name__ == "__main__":
    main()
