"""Real-IMU-only Stage-3 fine-tuning data-size sweep with fixed test trials.

This is the real-only counterpart to
``run_stage3only_fixed_test_ratio_sweep.py``.  For each target participant it
loads the matching C1 real-only-pretrained checkpoints, freezes Stage 1/2, and
fine-tunes only Stage 3 with selected target-participant *real* IMU trials.
No virtual IMU trials are used in pretraining, validation, fine-tuning, or
testing.  The real test trials are copied from the B3 ratio=1.0 split for each
participant/seed and are kept fixed at all lower fine-tuning ratios.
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

from finetune_p10_from_mixed_stage1234 import instantiate_stage1, instantiate_stage2, instantiate_stage3, load_state
from run_mixed_real_virtual_s1s2_stage1234 import (
    append_domain_flag,
    assign_real_holdout_subject_split,
    make_loaders,
    subset_window_data,
)
from run_s1s2_mocap_s3_frame_stage1234 import ROTATION_NAMES, build_window_dataset as build_real_window_dataset, train_model_seq
from run_single_gait_cycle_stage1234 import Scaler, geodesic_deg, mae, predict, rmse, set_seed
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


@dataclass
class PreparedRealOnlySubject:
    subject: str
    pretrained_dir: Path
    target_x3: np.ndarray
    target_y3: np.ndarray
    target_data: dict[str, np.ndarray]
    target_index: pd.DataFrame
    device: torch.device
    base_train_windows: int


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_subject(args: argparse.Namespace, subject: str) -> PreparedRealOnlySubject:
    """Build frozen Stage-1/2 target inputs using real-only-pretrained models."""
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    pretrained_template = Path(args.pretrained_dir_template.format(subject=subject))
    pretrained_dir = pretrained_template if pretrained_template.is_absolute() else workspace_root / pretrained_template
    checkpoints = [pretrained_dir / stage / "best_model.pt" for stage in ("stage1", "stage2", "stage3")]
    if not all(path.exists() for path in checkpoints):
        raise FileNotFoundError(f"Missing C1 real-only-pretrained checkpoints: {pretrained_dir}")

    print(f"[{subject}] Building real IMU windows and frozen Stage-1/2 inputs...", flush=True)
    real_data, real_index, _ = build_real_window_dataset(
        Path(args.real_data_root), args.seq_len, args.stride, args.seed, "trial", "knee_ankle"
    )
    keep_mask = ~real_index["subject_id"].astype(str).eq("P11").to_numpy()
    real_data = subset_window_data(real_data, keep_mask)
    real_index = real_index.loc[keep_mask].reset_index(drop=True)
    target_mask = real_index["subject_id"].astype(str).eq(subject).to_numpy()
    if not target_mask.any():
        raise RuntimeError(f"No real IMU windows found for {subject}")
    target_data = subset_window_data(real_data, target_mask)
    target_index = real_index.loc[target_mask].reset_index(drop=True)

    # This exactly follows the base C1 holdout logic: target-participant real
    # windows are held out while the scaler is fit with non-target train windows.
    base_index = assign_real_holdout_subject_split(
        real_index, subject, args.valid_ratio_remaining_real, args.seed
    )
    base_train_idx = np.where(base_index["split"].to_numpy() == "train")[0]
    if len(base_train_idx) == 0:
        raise RuntimeError(f"No base real-IMU training windows remain for {subject}")

    base_x = append_domain_flag(real_data["x"], "real")
    target_x = append_domain_flag(target_data["x"], "real")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    x_scaler1 = Scaler.fit(base_x[base_train_idx], axes=(0, 1))
    y_scaler1 = Scaler.fit(real_data["y1"].reshape(len(base_x), -1)[base_train_idx], axes=(0,))
    model1 = load_state(instantiate_stage1(args), checkpoints[0], device)
    base_pred1 = y_scaler1.inverse(
        predict(model1, x_scaler1.transform(base_x), device, args.batch_size)
    ).reshape(len(base_x), args.seq_len, 12)
    target_pred1 = y_scaler1.inverse(
        predict(model1, x_scaler1.transform(target_x), device, args.batch_size)
    ).reshape(len(target_x), args.seq_len, 12)
    del model1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_stage2_input = np.concatenate([base_x, base_pred1], axis=-1)
    target_stage2_input = np.concatenate([target_x, target_pred1], axis=-1)
    x_scaler2 = Scaler.fit(base_stage2_input[base_train_idx], axes=(0, 1))
    y_scaler2 = Scaler.fit(real_data["y2"].reshape(len(base_x), -1)[base_train_idx], axes=(0,))
    model2 = load_state(instantiate_stage2(args), checkpoints[1], device)
    base_pred2 = y_scaler2.inverse(
        predict(model2, x_scaler2.transform(base_stage2_input), device, args.batch_size)
    ).reshape(len(base_x), args.seq_len, 24)
    target_pred2 = y_scaler2.inverse(
        predict(model2, x_scaler2.transform(target_stage2_input), device, args.batch_size)
    ).reshape(len(target_x), args.seq_len, 24)
    del model2, base_pred1, target_pred1, base_stage2_input, target_stage2_input
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_stage3_input = np.concatenate([base_x, base_pred2], axis=-1)
    target_stage3_input = np.concatenate([target_x, target_pred2], axis=-1)
    x_scaler3 = Scaler.fit(base_stage3_input[base_train_idx], axes=(0, 1))
    target_x3 = x_scaler3.transform(target_stage3_input).astype(np.float32)
    target_y3 = target_data["y3"].reshape(len(target_x3), -1).astype(np.float32)
    del base_x, target_x, base_pred2, target_pred2, base_stage3_input, target_stage3_input
    if device.type == "cuda":
        torch.cuda.empty_cache()

    expected_flat_label_dim = args.seq_len * 36
    if target_x3.shape[-1] != 50 or target_y3.shape[-1] != expected_flat_label_dim:
        raise AssertionError(
            "Expected Stage 3 windows [N,T,50] -> [N,T*36], "
            f"got {target_x3.shape} -> {target_y3.shape}"
        )
    return PreparedRealOnlySubject(
        subject=subject,
        pretrained_dir=pretrained_dir,
        target_x3=target_x3,
        target_y3=target_y3,
        target_data=target_data,
        target_index=target_index,
        device=device,
        base_train_windows=int(len(base_train_idx)),
    )


def run_one(
    prepared: PreparedRealOnlySubject,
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
    train_idx, valid_idx, test_idx, metadata = indices_for_run(prepared, source_split, fixed_trials)

    out_dir = output_root / "runs" / subject / f"{ratio_label(ratio)}_seed{split_seed}"
    stage3_dir = out_dir / "stage3"
    stage3_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    model3 = load_state(instantiate_stage3(args), prepared.pretrained_dir / "stage3" / "best_model.pt", prepared.device)
    loader_train, loader_valid = make_loaders(prepared.target_x3, prepared.target_y3, train_idx, valid_idx, args.batch_size)
    model3, _ = train_model_seq(
        model3,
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
    torch.save(model3.state_dict(), stage3_dir / "best_model.pt")
    pred3 = predict(model3, prepared.target_x3, prepared.device, args.batch_size).reshape(-1, args.seq_len, 6, 6)
    gt3 = prepared.target_y3.reshape(-1, args.seq_len, 6, 6)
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
        "stage3_only_finetune": True,
        "pretraining": "real IMU only; no virtual IMU pretraining windows",
        "fine_tuning": "target-participant real IMU windows only; no virtual IMU windows",
        "stage1_stage2": "matching real-only-pretrained checkpoints reused without fine-tuning",
        "pretrained_dir": str(prepared.pretrained_dir),
        "source_full_stage123_split": str(source_split),
        "fixed_test_trials": sorted(fixed_trials),
        "real_train_windows": int(len(train_idx)),
        "virtual_train_windows": 0,
        "valid_windows": int(len(valid_idx)),
        "fixed_test_windows": int(len(test_idx)),
        "base_real_train_windows_for_scalers": prepared.base_train_windows,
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
        "real_train_windows": int(len(train_idx)),
        "virtual_train_windows": 0,
        "valid_windows": int(len(valid_idx)),
        "fixed_test_windows": int(len(test_idx)),
        "num_test_trials": int(len(trial_report)),
        "output_dir": str(out_dir),
    }


def write_summary(root: Path, runs: pd.DataFrame, skipped: pd.DataFrame) -> None:
    runs.to_csv(root / "per_run_fixed_ratio100_testset_realonly_macro_6angle_rmse.csv", index=False)
    mean = (
        runs.groupby(["subject_id", "finetune_rate"], as_index=False)
        .agg(
            macro_6angle_rmse_mean_deg=("macro_6angle_rmse_deg", "mean"),
            macro_6angle_rmse_std_deg=("macro_6angle_rmse_deg", "std"),
            n_runs=("macro_6angle_rmse_deg", "count"),
        )
        .sort_values(["subject_id", "finetune_rate"])
    )
    mean.to_csv(root / "mean_fixed_ratio100_testset_realonly_macro_6angle_rmse.csv", index=False)
    cross_subject = (
        mean.groupby("finetune_rate", as_index=False)
        .agg(
            mean_macro_6angle_rmse_deg=("macro_6angle_rmse_mean_deg", "mean"),
            subject_count=("subject_id", "count"),
        )
        .sort_values("finetune_rate")
    )
    cross_subject.to_csv(root / "cross_subject_fixed_ratio100_testset_realonly_macro_6angle_rmse.csv", index=False)
    skipped.to_csv(root / "skipped_fixed_ratio100_testset_realonly_stage3only.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    for subject, frame in mean.groupby("subject_id", sort=True):
        frame = frame.sort_values("finetune_rate")
        ax.plot(frame["finetune_rate"], frame["macro_6angle_rmse_mean_deg"], marker="o", linewidth=1.8, markersize=4.5, label=subject)
    ax.set_xlabel("Fine-tuning data ratio (real IMU trials only)")
    ax.set_ylabel("Mean of six joint-angle RMSEs (deg)")
    ax.set_title("C1 real-only pretraining and real-only Stage 3 fine-tuning")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=5, frameon=False)
    fig.savefig(root / "realonly_stage3only_macro_rmse_vs_finetune_rate.png", dpi=300)
    fig.savefig(root / "realonly_stage3only_macro_rmse_vs_finetune_rate.pdf")
    plt.close(fig)

    lines = [
        "C1 real-only-pretraining and real-only Stage-3-only fine-tuning data-size sweep",
        "",
        "Stage 1 and Stage 2 are frozen matching real-only-pretrained checkpoints.",
        "Stage 3 is initialized from the matching real-only-pretrained Stage 3 checkpoint.",
        "No virtual IMU data are used in pretraining, fine-tuning, validation, or testing.",
        "For each subject/seed, ratio=1.0 real test trials are fixed for all ratios.",
        "Primary Stage-4 metric: arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values.",
        "",
        "Cross-subject mean macro RMSE by ratio:",
        cross_subject.to_string(index=False),
    ]
    if not skipped.empty:
        lines.extend(["", "Skipped runs:", skipped.to_string(index=False)])
    (root / "realonly_fixed_ratio100_testset_stage3only_finetune_rate_sweep_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default=",".join(SUBJECTS))
    parser.add_argument("--ratios", default=",".join(str(value) for value in RATIOS))
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--output_root", default="real_results/c4_realonly_pretrain_realonly_stage3only_finetune_lr1e3_datasize_sweep_fixed_ratio100_testset")
    parser.add_argument(
        "--pretrained_dir_template",
        default="real_results/b_realonly_pretrain_test{subject}_noP11_lr3e4_ep240",
        help="Checkpoint directory template for matching real-only pretraining.",
    )
    parser.add_argument("--fixed_test_table", default="real_results/b3_P4_P7_P8_P10_P15_stage3only_finetune_lr1e3_with_subject_virtual_finetune_rate_sweep_fixed_ratio100_testset/fixed_ratio100_test_trials_by_subject_seed.csv")
    parser.add_argument(
        "--source_split_root",
        default="",
        help="Optional packaged directory containing original trial-split CSV files.",
    )
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal")
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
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

    subjects = [value.strip() for value in args.subjects.split(",") if value.strip()]
    ratios = [float(value) for value in args.ratios.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if set(subjects) - set(SUBJECTS):
        raise ValueError(f"Unsupported subjects: {sorted(set(subjects) - set(SUBJECTS))}")
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    real_data_root = Path(args.real_data_root)
    args.real_data_root = str(real_data_root if real_data_root.is_absolute() else package_root / real_data_root)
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
            "pretraining": "real IMU only",
            "fine_tuning": "target-participant real IMU trials only",
            "stage3_only_finetune": True,
            "stage1_stage2": "frozen real-only-pretrained checkpoints",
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
                            "virtual_train_windows": 0,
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
