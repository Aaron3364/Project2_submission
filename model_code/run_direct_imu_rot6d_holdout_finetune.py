"""Direct IMU-to-Rot6D ablation with subject-holdout fine-tuning.

This script mirrors the A2 mixed real/virtual experiment protocol while
removing Stage 1 and Stage 2 entirely:

    domain-aware two-shank IMU (24D + 2D domain flag) -> 6 x 6D rotation.

For one target subject, it first pretrains a direct model using the A2-style
mixed base split (target real IMU held out, P11 excluded, virtual IMU used for
base training).  It then fine-tunes the direct model on target real-IMU trials
split by whole trial, optionally adding that target's virtual IMU windows to
the fine-tuning training subset.  Stage 4 receives the usual ``stage3``
prediction file, so the continuous Hann/center-weighted evaluation pipeline is
unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from finetune_p10_from_mixed_stage1234 import make_p10_trial_split
from model_stage3 import Stage3TCNBiGRURot6D
from rotation_utils import rot6d_to_matrix
from run_mixed_real_virtual_s1s2_stage1234 import (
    append_domain_flag,
    assign_real_holdout_subject_split,
    build_virtual_windows_auto,
    filter_subjects_from_domain,
    make_loaders,
    parse_subject_list,
    subset_window_data,
)
from run_s1s2_mocap_s3_frame_stage1234 import (
    ROTATION_NAMES,
    build_window_dataset as build_real_window_dataset,
    train_model_seq,
)
from run_single_gait_cycle_stage1234 import (
    ANGLE_NAMES,
    Scaler,
    angle_metrics,
    geodesic_deg,
    mae,
    maybe_plot_stage4,
    predict,
    rmse,
    rot6d_to_angles,
    save_stage4_csv,
    set_seed,
)


DIRECT_INPUT_DIM = 26
ROT6D_OUTPUT_DIM = 36


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_from_launch(launch_cwd: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (launch_cwd / path).resolve()


def instantiate_direct_model(args: argparse.Namespace) -> Stage3TCNBiGRURot6D:
    return Stage3TCNBiGRURot6D(
        input_dim=DIRECT_INPUT_DIM,
        output_dim=args.seq_len * ROT6D_OUTPUT_DIM,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )


def save_rot6d_predictions(
    path: Path,
    pred_rot6d: np.ndarray,
    gt_rot6d: np.ndarray,
    data: dict[str, Any],
    split: np.ndarray,
    domain: str,
) -> None:
    n, seq_len = pred_rot6d.shape[:2]
    with torch.no_grad():
        pred_rotation_matrix = rot6d_to_matrix(
            torch.tensor(pred_rot6d.reshape(-1, 6, 6), dtype=torch.float32)
        ).numpy().reshape(n, seq_len, 6, 3, 3)
        gt_rotation_matrix = rot6d_to_matrix(
            torch.tensor(gt_rot6d.reshape(-1, 6, 6), dtype=torch.float32)
        ).numpy().reshape(n, seq_len, 6, 3, 3)
    np.savez_compressed(
        path,
        pred_rot6d=pred_rot6d,
        gt_rot6d=gt_rot6d,
        pred_rotation_matrix=pred_rotation_matrix,
        gt_rotation_matrix=gt_rotation_matrix,
        domain=np.full((n,), domain),
        sample_id=data["sample_id"],
        subject_id=data["subject_id"],
        trial_id=data["trial_id"],
        cycle_id=data["cycle_id"],
        split=split,
        rotation_joint_names=np.asarray(ROTATION_NAMES),
    )


def stage3_metrics(pred: np.ndarray, gt: np.ndarray, test_idx: np.ndarray) -> dict[str, Any]:
    geo_mean, geo_per_joint = geodesic_deg(pred[test_idx], gt[test_idx])
    return {
        "rot6d_rmse": rmse(pred[test_idx], gt[test_idx]),
        "rot6d_mae": mae(pred[test_idx], gt[test_idx]),
        "geodesic_error_deg": geo_mean,
        "per_joint_geodesic_error_deg": geo_per_joint,
        "test_windows": int(len(test_idx)),
    }


def save_window_stage4(
    stage4_dir: Path,
    pred_rot6d: np.ndarray,
    data: dict[str, Any],
    test_idx: np.ndarray,
    title: str,
) -> dict[str, Any]:
    pred_angles = rot6d_to_angles(pred_rot6d, ROTATION_NAMES)
    overall, per_angle = angle_metrics(pred_angles[test_idx], data["angles"][test_idx], ANGLE_NAMES)
    write_json(stage4_dir / "test_metrics.json", {"overall": overall, "per_angle": per_angle})
    pd.DataFrame(per_angle).to_csv(stage4_dir / "per_angle_metrics.csv", index=False)
    save_stage4_csv(
        stage4_dir / "stage4_angle_predictions.csv",
        pred_angles[test_idx],
        data["angles"][test_idx],
        data["sample_id"][test_idx],
        data["subject_id"][test_idx],
        data["trial_id"][test_idx],
        data["cycle_id"][test_idx],
        ANGLE_NAMES,
    )
    np.savez_compressed(
        stage4_dir / "stage4_angle_predictions.npz",
        pred_angles_deg=pred_angles[test_idx],
        gt_angles_deg=data["angles"][test_idx],
        angle_names=np.asarray(ANGLE_NAMES),
        sample_id=data["sample_id"][test_idx],
        subject_id=data["subject_id"][test_idx],
        trial_id=data["trial_id"][test_idx],
        cycle_id=data["cycle_id"][test_idx],
    )
    maybe_plot_stage4(stage4_dir, pred_angles[test_idx], data["angles"][test_idx], ANGLE_NAMES, title)
    return overall


def train_direct_model(
    model: Stage3TCNBiGRURot6D,
    x: np.ndarray,
    y_flat: np.ndarray,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    args: argparse.Namespace,
    stage_dir: Path,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    device: torch.device,
) -> Stage3TCNBiGRURot6D:
    if not len(train_idx) or not len(valid_idx):
        raise RuntimeError(f"Direct Rot6D training split is invalid: train={len(train_idx)}, valid={len(valid_idx)}")
    loaders = make_loaders(x, y_flat, train_idx, valid_idx, args.batch_size)
    model, _ = train_model_seq(
        model,
        *loaders,
        device,
        args.seq_len,
        max_epochs,
        patience,
        learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        stage_dir,
        loss_extra="rot6d_geo",
    )
    torch.save(model.state_dict(), stage_dir / "best_model.pt")
    return model


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    launch_cwd = Path.cwd().resolve()
    project_root = Path(args.project_root).resolve()
    pretrain_out = resolve_from_launch(launch_cwd, args.pretrain_output_dir)
    finetune_out = resolve_from_launch(launch_cwd, args.finetune_output_dir)
    reuse_pretrained_dir = (
        resolve_from_launch(launch_cwd, args.reuse_pretrained_dir)
        if args.reuse_pretrained_dir
        else None
    )
    if args.pretrain_only and reuse_pretrained_dir is not None:
        raise ValueError("--pretrain_only cannot be combined with --reuse_pretrained_dir")
    os.chdir(project_root)
    real_root = Path(args.real_data_root)
    virtual_root = Path(args.virtual_data_root)

    for out in (pretrain_out, finetune_out):
        (out / "stage3").mkdir(parents=True, exist_ok=True)
        (out / "stage4").mkdir(parents=True, exist_ok=True)

    print("Building A2-matched real and virtual window datasets...")
    real_data_all, real_index_all, real_skipped = build_real_window_dataset(
        real_root, args.seq_len, args.stride, args.seed, args.real_split_unit, args.stage1_label_set
    )
    virtual_data_all, virtual_index_all, virtual_skipped, virtual_format = build_virtual_windows_auto(
        virtual_root, args.seq_len, args.stride, args.seed, args.virtual_split_unit, args.stage1_label_set
    )

    excluded_real_subjects = parse_subject_list(args.exclude_real_subjects)
    base_real_data, base_real_index = filter_subjects_from_domain(
        real_data_all, real_index_all, excluded_real_subjects
    )
    base_real_index = assign_real_holdout_subject_split(
        base_real_index, args.subject_id, args.valid_ratio_remaining_real, args.seed
    )

    # Base pretraining mirrors A2: the holdout subject's virtual IMU is excluded.
    excluded_virtual_base = parse_subject_list(args.exclude_virtual_subjects)
    if args.subject_id not in excluded_virtual_base:
        excluded_virtual_base.append(args.subject_id)
    base_virtual_data, base_virtual_index = filter_subjects_from_domain(
        virtual_data_all, virtual_index_all, excluded_virtual_base
    )
    base_virtual_index = base_virtual_index.copy()
    base_virtual_index["split"] = "train"
    base_virtual_index["domain"] = "virtual"

    base_real_x = append_domain_flag(base_real_data["x"], "real")
    base_virtual_x = append_domain_flag(base_virtual_data["x"], "virtual")
    base_x = np.concatenate([base_real_x, base_virtual_x], axis=0)
    base_y3 = np.concatenate([base_real_data["y3"], base_virtual_data["y3"]], axis=0)
    n_base_real = len(base_real_data["sample_id"])
    base_real_split = base_real_index["split"].to_numpy()
    base_train_idx = np.concatenate(
        [np.where(base_real_split == "train")[0], n_base_real + np.arange(len(base_virtual_data["sample_id"]))]
    )
    base_valid_idx = np.where(base_real_split == "valid")[0]
    base_test_idx = np.where(base_real_split == "test")[0]
    if not len(base_train_idx) or not len(base_valid_idx) or not len(base_test_idx):
        raise RuntimeError("Base holdout split has an empty train, validation, or test partition.")
    if np.any(base_real_data["subject_id"][base_train_idx[base_train_idx < n_base_real]].astype(str) == args.subject_id):
        raise RuntimeError(f"{args.subject_id} leaked into direct-model base real training.")
    assert base_x.shape[1:] == (args.seq_len, DIRECT_INPUT_DIM)

    # Target fine-tuning follows the exact A2 trial-level 70/15/15 logic.
    target_split_index, target_split_report = make_p10_trial_split(
        real_index_all,
        args.subject_id,
        args.finetune_ratio,
        args.finetune_train_ratio,
        args.finetune_valid_ratio,
        args.finetune_seed,
    )
    target_mask = real_index_all["subject_id"].astype(str).eq(args.subject_id).to_numpy()
    target_data = subset_window_data(real_data_all, target_mask)
    target_index = target_split_index[target_split_index["subject_id"].astype(str) == args.subject_id].reset_index(drop=True)
    target_split = target_index["finetune_split"].to_numpy()
    ft_train_idx = np.where(target_split == "train")[0]
    ft_valid_idx = np.where(target_split == "valid")[0]
    ft_test_idx = np.where(target_split == "test")[0]
    if not len(ft_train_idx) or not len(ft_valid_idx) or not len(ft_test_idx):
        raise RuntimeError(
            f"Invalid {args.subject_id} fine-tuning split: train={len(ft_train_idx)}, "
            f"valid={len(ft_valid_idx)}, test={len(ft_test_idx)}"
        )

    # A2's fine-tuning scaler reconstruction includes all non-P11 virtual
    # windows. The target virtual subset is then appended only to FT training.
    finetune_virtual_excluded = parse_subject_list(args.exclude_virtual_subjects)
    scaler_virtual_data, scaler_virtual_index = filter_subjects_from_domain(
        virtual_data_all, virtual_index_all, finetune_virtual_excluded
    )
    scaler_virtual_index = scaler_virtual_index.copy()
    scaler_virtual_index["split"] = "train"
    scaler_virtual_index["domain"] = "virtual"
    target_virtual_mask = scaler_virtual_index["subject_id"].astype(str).eq(args.subject_id).to_numpy()
    target_virtual_data = subset_window_data(scaler_virtual_data, target_virtual_mask)
    if not len(target_virtual_data["sample_id"]):
        raise RuntimeError(f"No virtual IMU windows were found for {args.subject_id} fine-tuning.")

    scaler_real_x = append_domain_flag(base_real_data["x"], "real")
    scaler_virtual_x = append_domain_flag(scaler_virtual_data["x"], "virtual")
    scaler_x = np.concatenate([scaler_real_x, scaler_virtual_x], axis=0)
    scaler_train_idx = np.concatenate(
        [np.where(base_real_split == "train")[0], n_base_real + np.arange(len(scaler_virtual_data["sample_id"]))]
    )
    # The base model uses the scaler fitted only from its own mixed training
    # domain.  Fine-tuning follows A2's scaler reconstruction convention,
    # whose virtual portion includes the target subject's virtual windows.
    pretrain_x_scaler = Scaler.fit(base_x[base_train_idx], axes=(0, 1))
    finetune_x_scaler = Scaler.fit(scaler_x[scaler_train_idx], axes=(0, 1))

    target_x = finetune_x_scaler.transform(append_domain_flag(target_data["x"], "real"))
    target_y3_flat = target_data["y3"].reshape(len(target_data["sample_id"]), -1).astype(np.float32)
    target_virtual_x = finetune_x_scaler.transform(append_domain_flag(target_virtual_data["x"], "virtual"))
    target_virtual_y3_flat = target_virtual_data["y3"].reshape(len(target_virtual_data["sample_id"]), -1).astype(np.float32)
    ft_x = np.concatenate([target_x, target_virtual_x], axis=0)
    ft_y3_flat = np.concatenate([target_y3_flat, target_virtual_y3_flat], axis=0)
    ft_train_idx_with_virtual = np.concatenate(
        [ft_train_idx, len(target_x) + np.arange(len(target_virtual_x))]
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")
    if reuse_pretrained_dir is None:
        print(
            f"Base direct pretrain: real train/valid/test={np.sum(base_real_split == 'train')}/"
            f"{len(base_valid_idx)}/{len(base_test_idx)}, virtual train={len(base_virtual_data['sample_id'])}"
        )
    else:
        checkpoint_path = reuse_pretrained_dir / "stage3" / "best_model.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing reusable direct-model checkpoint: {checkpoint_path}")
        print(f"Reusing direct base checkpoint: {checkpoint_path}")
    print(
        f"{args.subject_id} direct fine-tune: real train/valid/test={len(ft_train_idx)}/"
        f"{len(ft_valid_idx)}/{len(ft_test_idx)}, virtual train={len(target_virtual_x)}"
    )

    # Direct base pretraining, or checkpoint reuse for a fine-tuning-only sweep.
    if reuse_pretrained_dir is None:
        base_x_scaled = pretrain_x_scaler.transform(base_x)
        base_y3_flat = base_y3.reshape(len(base_x), -1).astype(np.float32)
        base_model = instantiate_direct_model(args)
        print("\nDirect IMU -> Rot6D base pretraining")
        base_model = train_direct_model(
            base_model,
            base_x_scaled,
            base_y3_flat,
            base_train_idx,
            base_valid_idx,
            args,
            pretrain_out / "stage3",
            args.pretrain_max_epochs,
            args.pretrain_patience,
            args.pretrain_learning_rate,
            device,
        )
        base_pred3 = predict(base_model, base_x_scaled, device, args.batch_size).reshape(
            len(base_x), args.seq_len, 6, 6
        )
        base_gt3 = base_y3.reshape(len(base_x), args.seq_len, 6, 6)
        base_metrics = stage3_metrics(base_pred3, base_gt3, base_test_idx)
        write_json(pretrain_out / "stage3" / "test_metrics.json", base_metrics)
        base_split = np.full((len(base_x),), "unused", dtype=object)
        base_split[base_train_idx] = "train"
        base_split[base_valid_idx] = "valid"
        base_split[base_test_idx] = "test"
        base_target_data = {
            key: np.concatenate([base_real_data[key], base_virtual_data[key]])
            for key in ("sample_id", "subject_id", "trial_id", "cycle_id")
        }
        save_rot6d_predictions(
            pretrain_out / "stage3" / "stage3_predictions.npz",
            base_pred3,
            base_gt3,
            base_target_data,
            base_split,
            "mixed",
        )
        save_window_stage4(
            pretrain_out / "stage4",
            base_pred3,
            {**base_target_data, "angles": np.concatenate([base_real_data["angles"], base_virtual_data["angles"]], axis=0)},
            base_test_idx,
            f"{args.subject_id} direct IMU-to-Rot6D base Stage4",
        )

    if args.pretrain_only:
        # Keep the independently reusable checkpoint self-describing. The
        # target-subject fine-tuning split is intentionally not constructed as
        # an experiment output in this mode.
        base_real_index.to_csv(pretrain_out / "real_window_index_with_split.csv", index=False)
        base_virtual_index.to_csv(pretrain_out / "virtual_window_index_with_split.csv", index=False)
        base_real_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(
            pretrain_out / "real_split_report_by_subject.csv", index=False
        )
        base_virtual_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(
            pretrain_out / "virtual_split_report_by_subject.csv", index=False
        )
        pd.DataFrame(
            [
                {"domain": "real", "split": split, "windows": int(np.sum(base_real_split == split))}
                for split in ("train", "valid", "test")
            ]
            + [{"domain": "virtual", "split": "train", "windows": int(len(base_virtual_data["sample_id"]))}]
        ).to_csv(pretrain_out / "split_report_by_domain.csv", index=False)
        write_json(
            pretrain_out / "config_used.json",
            {
                "experiment": "direct_imu_to_rot6d_mixed_pretrain_subject_holdout",
                "pretrain_only": True,
                "subject_id": args.subject_id,
                "data": {
                    "real_data_root": str(real_root),
                    "virtual_data_root": str(virtual_root),
                    "virtual_format": virtual_format,
                },
                "model": {
                    "input": "2 shank IMUs 24D + domain one-hot 2D",
                    "input_dim": DIRECT_INPUT_DIM,
                    "output": "6 lower-limb rotations x 6D",
                    "output_dim": ROT6D_OUTPUT_DIM,
                },
                "split": {
                    "real_split_unit": args.real_split_unit,
                    "virtual_split_unit": args.virtual_split_unit,
                    "holdout_real_subject": args.subject_id,
                    "excluded_real_subjects": excluded_real_subjects,
                    "excluded_virtual_subjects": excluded_virtual_base,
                    "virtual_train_only": True,
                },
                "counts": {
                    "real_train_windows": int(np.sum(base_real_split == "train")),
                    "real_valid_windows": int(len(base_valid_idx)),
                    "real_test_windows": int(len(base_test_idx)),
                    "virtual_train_windows": int(len(base_virtual_data["sample_id"])),
                },
                "training": {
                    "learning_rate": args.pretrain_learning_rate,
                    "max_epochs": args.pretrain_max_epochs,
                    "patience": args.pretrain_patience,
                    "batch_size": args.batch_size,
                    "weight_decay": args.weight_decay,
                    "gradient_clip_norm": args.gradient_clip_norm,
                },
                "stage3_test_metrics": base_metrics,
            },
        )
        (pretrain_out / "experiment_summary.txt").write_text(
            "\n".join(
                [
                    "Direct IMU-to-Rot6D mixed pretraining only",
                    f"Held-out real-IMU subject: {args.subject_id}",
                    "Input: two-shank IMU 24D + domain one-hot 2D = 26D per frame.",
                    "Output: six lower-limb 6D rotations = 36D per frame.",
                    f"Base Stage3 Rot6D RMSE on the held-out real subject: {base_metrics['rot6d_rmse']:.6f}",
                    f"Base Stage3 geodesic error: {base_metrics['geodesic_error_deg']:.4f} deg.",
                    "The saved stage3/best_model.pt is intended for downstream Stage-3-only fine-tuning.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print("\nDirect pretraining-only run complete.")
        return

    # Direct target fine-tuning from the base direct checkpoint.
    finetune_model = instantiate_direct_model(args)
    checkpoint_dir = reuse_pretrained_dir if reuse_pretrained_dir is not None else pretrain_out
    finetune_model.load_state_dict(torch.load(checkpoint_dir / "stage3" / "best_model.pt", map_location=device))
    print("\nDirect IMU -> Rot6D target fine-tuning")
    finetune_model = train_direct_model(
        finetune_model,
        ft_x,
        ft_y3_flat,
        ft_train_idx_with_virtual,
        ft_valid_idx,
        args,
        finetune_out / "stage3",
        args.finetune_max_epochs,
        args.finetune_patience,
        args.finetune_learning_rate,
        device,
    )
    target_pred3 = predict(finetune_model, target_x, device, args.batch_size).reshape(
        len(target_x), args.seq_len, 6, 6
    )
    target_gt3 = target_data["y3"].reshape(len(target_x), args.seq_len, 6, 6)
    finetune_metrics = stage3_metrics(target_pred3, target_gt3, ft_test_idx)
    write_json(finetune_out / "stage3" / "test_metrics.json", finetune_metrics)
    save_rot6d_predictions(
        finetune_out / "stage3" / "stage3_predictions.npz",
        target_pred3,
        target_gt3,
        target_data,
        target_split,
        "real",
    )
    finetune_window_stage4 = save_window_stage4(
        finetune_out / "stage4",
        target_pred3,
        target_data,
        ft_test_idx,
        f"{args.subject_id} direct IMU-to-Rot6D fine-tuned Stage4",
    )

    base_real_index.to_csv(pretrain_out / "real_window_index_with_split.csv", index=False)
    base_virtual_index.to_csv(pretrain_out / "virtual_window_index_with_split.csv", index=False)
    base_real_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(
        pretrain_out / "real_split_report_by_subject.csv", index=False
    )
    base_virtual_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(
        pretrain_out / "virtual_split_report_by_subject.csv", index=False
    )
    pd.DataFrame(
        [
            {"domain": "real", "split": split, "windows": int(np.sum(base_real_split == split))}
            for split in ("train", "valid", "test")
        ]
        + [{"domain": "virtual", "split": "train", "windows": int(len(base_virtual_data["sample_id"]))}]
    ).to_csv(pretrain_out / "split_report_by_domain.csv", index=False)
    target_split_index.to_csv(finetune_out / "real_window_index_with_finetune_split.csv", index=False)
    target_split_report.to_csv(finetune_out / f"{args.subject_id}_finetune_split_by_trial.csv", index=False)
    real_skipped.to_csv(finetune_out / "real_skipped_trials.csv", index=False)
    virtual_skipped.to_csv(finetune_out / "virtual_skipped_trials.csv", index=False)

    base_config = {
        "experiment": "c3_direct_imu_to_rot6d_mixed_pretrain_subject_holdout",
        "subject_id": args.subject_id,
        "data": {"real_data_root": str(real_root), "virtual_data_root": str(virtual_root), "virtual_format": virtual_format},
        "model": {"input": "2 shank IMUs 24D + domain one-hot 2D", "input_dim": DIRECT_INPUT_DIM, "output": "6 lower-limb rotations x 6D", "output_dim": ROT6D_OUTPUT_DIM},
        "split": {"real_split_unit": args.real_split_unit, "virtual_split_unit": args.virtual_split_unit, "holdout_real_subject": args.subject_id, "excluded_real_subjects": excluded_real_subjects, "excluded_virtual_subjects": excluded_virtual_base, "virtual_train_only": True},
        "counts": {"real_train_windows": int(np.sum(base_real_split == "train")), "real_valid_windows": int(len(base_valid_idx)), "real_test_windows": int(len(base_test_idx)), "virtual_train_windows": int(len(base_virtual_data["sample_id"]))},
        "training": {"learning_rate": args.pretrain_learning_rate, "max_epochs": args.pretrain_max_epochs, "patience": args.pretrain_patience, "batch_size": args.batch_size, "weight_decay": args.weight_decay, "gradient_clip_norm": args.gradient_clip_norm},
        "checkpoint_reused_from": str(reuse_pretrained_dir) if reuse_pretrained_dir is not None else None,
    }
    write_json(pretrain_out / "config_used.json", base_config)
    finetune_config = {
        "experiment": "c3_direct_imu_to_rot6d_finetune_with_subject_virtual",
        "pretrained_dir": str(checkpoint_dir),
        "subject_id": args.subject_id,
        "finetune_ratio": args.finetune_ratio,
        "finetune_seed": args.finetune_seed,
        "trial_split": {"train_ratio": args.finetune_train_ratio, "valid_ratio": args.finetune_valid_ratio, "test_ratio": 1.0 - args.finetune_train_ratio - args.finetune_valid_ratio, "selected_trial_count": int(target_split_report[["condition", "trial_id"]].drop_duplicates().shape[0])},
        "model": {"input_dim": DIRECT_INPUT_DIM, "output_dim": ROT6D_OUTPUT_DIM, "direct_imu_to_rot6d": True, "stage1_skipped": True, "stage2_skipped": True},
        "virtual_assistance": {"enabled": True, "target_virtual_train_windows": int(len(target_virtual_x)), "added_to": "fine-tune train only"},
        "scaler": {"fitted_on": "A2-matched fine-tune scaler reconstruction: non-holdout real train windows plus non-P11 virtual train windows"},
        "training": {"learning_rate": args.finetune_learning_rate, "max_epochs": args.finetune_max_epochs, "patience": args.finetune_patience, "batch_size": args.batch_size, "weight_decay": args.weight_decay, "gradient_clip_norm": args.gradient_clip_norm},
    }
    write_json(finetune_out / "config_used.json", finetune_config)

    if reuse_pretrained_dir is None:
        pretrain_summary = f"""C3 Direct IMU-to-Rot6D Mixed Base Pretraining

Target real-IMU holdout: {args.subject_id}
Skipped stages: Stage 1, Stage 2
Direct model: [window={args.seq_len}, IMU 24D + domain one-hot 2D = 26D] -> [6 x 6D = 36D]
Base real train/valid/test windows: {np.sum(base_real_split == 'train')} / {len(base_valid_idx)} / {len(base_test_idx)}
Base virtual training windows: {len(base_virtual_data['sample_id'])}
Target virtual IMU excluded from base pretraining: yes
Base Stage3 Rot6D RMSE on held-out target real windows: {base_metrics['rot6d_rmse']:.6f}
Base Stage3 geodesic error: {base_metrics['geodesic_error_deg']:.4f} deg
"""
    else:
        pretrain_summary = f"""C3 Direct IMU-to-Rot6D Checkpoint Reuse

Target real-IMU holdout: {args.subject_id}
Skipped stages: Stage 1, Stage 2
Reusable mixed-pretraining checkpoint: {checkpoint_dir / 'stage3' / 'best_model.pt'}
No base pretraining was rerun. This output directory only records the matching
split metadata and the target-subject fine-tuning run.
"""
    (pretrain_out / "experiment_summary.txt").write_text(pretrain_summary, encoding="utf-8")
    finetune_summary = f"""C3 Direct IMU-to-Rot6D Fine-tuning

Target subject: {args.subject_id}
Skipped stages: Stage 1 and Stage 2. The direct Rot6D model is fine-tuned from C3 mixed pretraining.
Input: two-shank IMU 24D + domain one-hot 2D = 26D per frame
Output: six lower-limb 6D rotations = 36D per frame
Fine-tune split: whole trials first, then sliding windows (train/valid/test = {args.finetune_train_ratio:.2f}/{args.finetune_valid_ratio:.2f}/{1.0 - args.finetune_train_ratio - args.finetune_valid_ratio:.2f})
Fine-tune real windows: {len(ft_train_idx)} / {len(ft_valid_idx)} / {len(ft_test_idx)}
Target virtual IMU windows added to fine-tune train only: {len(target_virtual_x)}
Stage4: unchanged; continuous trial-level Hann/center-weighted fusion is run separately from stage3/stage3_predictions.npz.

Window-level held-out real test metrics:
- Rot6D RMSE: {finetune_metrics['rot6d_rmse']:.6f}
- Geodesic error: {finetune_metrics['geodesic_error_deg']:.4f} deg
- Stage4 sagittal RMSE: {finetune_window_stage4['overall_angle_rmse_deg']:.4f} deg
- Stage4 sagittal PCC: {finetune_window_stage4['overall_angle_corr']:.4f}
"""
    (finetune_out / "experiment_summary.txt").write_text(finetune_summary, encoding="utf-8")
    print("\nC3 direct IMU-to-Rot6D run complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--pretrain_output_dir", required=True)
    parser.add_argument("--finetune_output_dir", required=True)
    parser.add_argument(
        "--pretrain_only",
        action="store_true",
        help="Train and save only the subject-holdout direct pretrained checkpoint; skip target fine-tuning.",
    )
    parser.add_argument(
        "--reuse_pretrained_dir",
        default=None,
        help="Optional existing C3 base-pretraining directory. When supplied, skip base pretraining and fine-tune from its Stage 3 checkpoint.",
    )
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal")
    parser.add_argument("--virtual_data_root", default="data/pelvis_relative_virtual_imu_real_definition")
    parser.add_argument("--subject_id", required=True)
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finetune_seed", type=int, default=1042)
    parser.add_argument("--finetune_ratio", type=float, default=1.0)
    parser.add_argument("--finetune_train_ratio", type=float, default=0.70)
    parser.add_argument("--finetune_valid_ratio", type=float, default=0.15)
    parser.add_argument("--valid_ratio_remaining_real", type=float, default=0.15)
    parser.add_argument("--real_split_unit", choices=["window", "trial"], default="trial")
    parser.add_argument("--virtual_split_unit", choices=["window", "trial"], default="trial")
    parser.add_argument("--stage1_label_set", choices=["shank_foot", "knee_ankle"], default="knee_ankle")
    parser.add_argument("--exclude_real_subjects", default="P11")
    parser.add_argument("--exclude_virtual_subjects", default="P11")
    parser.add_argument("--pretrain_learning_rate", type=float, default=3e-4)
    parser.add_argument("--pretrain_max_epochs", type=int, default=240)
    parser.add_argument("--pretrain_patience", type=int, default=35)
    parser.add_argument("--finetune_learning_rate", type=float, default=2e-4)
    parser.add_argument("--finetune_max_epochs", type=int, default=80)
    parser.add_argument("--finetune_patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
