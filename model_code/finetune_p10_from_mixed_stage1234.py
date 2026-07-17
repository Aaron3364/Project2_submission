"""Fine-tune a mixed real/virtual Stage1-Stage4 model on a target real-IMU subject.

The pretrained experiment may use one subject as a real-IMU holdout.  This script adds a
Target-subject fine-tuning phase controlled by ``--p10_finetune_ratio``:

1. Rebuild the original pretrained training-domain data and scalers.
2. Load pretrained Stage1/2/3 ``best_model.pt`` checkpoints.
3. Select a fraction of target-subject trials for fine-tuning.
4. Split the selected target-subject real trials into train/valid/test by whole trial.
5. Optionally add target-subject virtual IMU windows to the fine-tuning train set only.
6. Fine-tune Stage1, then Stage2, then Stage3.
7. Run Stage4 on the held-out target-subject real fine-tune test trials.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from model_stage1 import Stage1TCNBiGRU
from model_stage2 import Stage2ResidualBiGRUAttention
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
    stage1_names_for_set,
    train_model_seq,
)
from run_single_gait_cycle_stage1234 import (
    ANGLE_NAMES,
    Scaler,
    angle_metrics,
    geodesic_deg,
    mae,
    maybe_plot_stage4,
    mpjpe,
    predict,
    rmse,
    rot6d_to_angles,
    save_stage4_csv,
    set_seed,
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def split_counts(n: int, train_ratio: float, valid_ratio: float) -> tuple[int, int, int]:
    if n <= 1:
        return n, 0, 0
    if n == 2:
        return 1, 0, 1
    n_train = max(1, int(math.floor(n * train_ratio)))
    n_valid = max(1, int(math.floor(n * valid_ratio)))
    if n_train + n_valid >= n:
        n_valid = max(1, n - n_train - 1)
    n_test = n - n_train - n_valid
    if n_test < 1:
        n_test = 1
        n_train = max(1, n - n_valid - n_test)
    return n_train, n_valid, n_test


def make_p10_trial_split(
    index: pd.DataFrame,
    subject_id: str,
    ratio: float,
    train_ratio: float,
    valid_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"p10_finetune_ratio must be in (0, 1], got {ratio}")
    subject_index = index[index["subject_id"].astype(str) == subject_id].copy().reset_index(drop=True)
    if subject_index.empty:
        raise ValueError(f"{subject_id} was not found in real IMU windows")

    trials = subject_index[["condition", "trial_id"]].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    order = np.arange(len(trials))
    rng.shuffle(order)
    n_selected = max(1, int(round(len(order) * ratio)))
    n_selected = min(n_selected, len(order))
    selected_order = order[:n_selected]
    n_train, n_valid, _ = split_counts(len(selected_order), train_ratio, valid_ratio)

    split_by_trial: dict[tuple[str, str], str] = {}
    for idx in selected_order[:n_train]:
        row = trials.iloc[int(idx)]
        split_by_trial[(str(row["condition"]), str(row["trial_id"]))] = "train"
    for idx in selected_order[n_train : n_train + n_valid]:
        row = trials.iloc[int(idx)]
        split_by_trial[(str(row["condition"]), str(row["trial_id"]))] = "valid"
    for idx in selected_order[n_train + n_valid :]:
        row = trials.iloc[int(idx)]
        split_by_trial[(str(row["condition"]), str(row["trial_id"]))] = "test"

    rows = []
    for _, row in subject_index.iterrows():
        out = row.copy()
        key = (str(row["condition"]), str(row["trial_id"]))
        out["finetune_split"] = split_by_trial.get(key, "unused")
        rows.append(out)
    split_index = pd.DataFrame(rows)
    split_report = (
        split_index[split_index["finetune_split"] != "unused"]
        .groupby(["condition", "trial_id", "finetune_split"])
        .size()
        .reset_index(name="windows")
        .sort_values(["condition", "trial_id", "finetune_split"])
        .reset_index(drop=True)
    )
    return split_index, split_report


def instantiate_stage1(args: argparse.Namespace) -> Stage1TCNBiGRU:
    return Stage1TCNBiGRU(
        input_dim=26,
        output_dim=args.seq_len * 12,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )


def instantiate_stage2(args: argparse.Namespace) -> Stage2ResidualBiGRUAttention:
    return Stage2ResidualBiGRUAttention(
        input_dim=38,
        output_dim=args.seq_len * 24,
        projection_dim=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
    )


def instantiate_stage3(args: argparse.Namespace) -> Stage3TCNBiGRURot6D:
    return Stage3TCNBiGRURot6D(
        input_dim=50,
        output_dim=args.seq_len * 36,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )


def load_state(model: torch.nn.Module, path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    launch_cwd = Path.cwd().resolve()
    project_root = Path(args.project_root).resolve()
    pretrained_dir = Path(args.pretrained_dir)
    if not pretrained_dir.is_absolute():
        pretrained_dir = (launch_cwd / pretrained_dir).resolve()
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = (launch_cwd / out).resolve()
    os.chdir(project_root)

    out.mkdir(parents=True, exist_ok=True)
    for sub in ("stage1", "stage2", "stage3", "stage4"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    real_root = Path(args.real_data_root)
    virtual_root = Path(args.virtual_data_root)
    stage1_names = stage1_names_for_set(args.stage1_label_set)

    print("Building real and virtual datasets...")
    real_data_all, real_index_all, real_skipped = build_real_window_dataset(
        real_root,
        args.seq_len,
        args.stride,
        args.seed,
        args.real_split_unit,
        args.stage1_label_set,
    )
    p10_split_index, p10_split_report = make_p10_trial_split(
        real_index_all,
        args.subject_id,
        args.p10_finetune_ratio,
        args.finetune_train_ratio,
        args.finetune_valid_ratio,
        args.finetune_seed,
    )
    p10_mask = real_index_all["subject_id"].astype(str).eq(args.subject_id).to_numpy()
    p10_data = subset_window_data(real_data_all, p10_mask)
    p10_index = p10_split_index[p10_split_index["subject_id"].astype(str) == args.subject_id].reset_index(drop=True)

    excluded_real_subjects = parse_subject_list(args.exclude_real_subjects)
    base_real_data, base_real_index = filter_subjects_from_domain(real_data_all, real_index_all, excluded_real_subjects)
    base_real_index = assign_real_holdout_subject_split(
        base_real_index,
        args.subject_id,
        args.valid_ratio_remaining_real,
        args.seed,
    )

    virtual_data_all, virtual_index_all, virtual_skipped, virtual_format = build_virtual_windows_auto(
        virtual_root,
        args.seq_len,
        args.stride,
        args.seed,
        args.virtual_split_unit,
        args.stage1_label_set,
    )
    # Keep target-subject virtual samples separate from the pretrained domain.
    # They may augment only the fine-tuning train split, never its validation
    # or real-IMU test trials.
    p10_virtual_count = 0
    p10_virtual_data = None
    p10_virtual_index = pd.DataFrame()
    if args.include_subject_virtual_in_finetune:
        target_virtual_mask = virtual_index_all["subject_id"].astype(str).eq(args.subject_id).to_numpy()
        p10_virtual_count = int(target_virtual_mask.sum())
        if p10_virtual_count > 0:
            p10_virtual_data = subset_window_data(virtual_data_all, target_virtual_mask)
            p10_virtual_index = virtual_index_all[target_virtual_mask].reset_index(drop=True)
        else:
            print(f"Warning: no {args.subject_id} virtual windows are available for fine-tuning.")

    excluded_virtual_subjects = parse_subject_list(args.exclude_virtual_subjects)
    if args.exclude_test_subject_virtual and args.subject_id not in excluded_virtual_subjects:
        excluded_virtual_subjects.append(args.subject_id)
    virtual_data, virtual_index = filter_subjects_from_domain(
        virtual_data_all, virtual_index_all, excluded_virtual_subjects
    )
    virtual_index = virtual_index.copy()
    virtual_index["split"] = "train"
    virtual_index["domain"] = "virtual"

    real_x = append_domain_flag(base_real_data["x"], "real")
    virtual_x = append_domain_flag(virtual_data["x"], "virtual")
    base_x = np.concatenate([real_x, virtual_x], axis=0)
    base_y1 = np.concatenate([base_real_data["y1"], virtual_data["y1"]], axis=0)
    base_y2 = np.concatenate([base_real_data["y2"], virtual_data["y2"]], axis=0)
    base_y3 = np.concatenate([base_real_data["y3"], virtual_data["y3"]], axis=0)
    n_base_real = len(base_real_data["sample_id"])
    base_real_split = base_real_index["split"].to_numpy()
    base_train_idx = np.concatenate([np.where(base_real_split == "train")[0], n_base_real + np.arange(len(virtual_data["sample_id"]))])

    p10_x = append_domain_flag(p10_data["x"], "real")
    p10_y1 = p10_data["y1"]
    p10_y2 = p10_data["y2"]
    p10_y3 = p10_data["y3"]
    p10_angles = p10_data["angles"]
    if p10_virtual_data is not None:
        p10v_x = append_domain_flag(p10_virtual_data["x"], "virtual")
        p10v_y1 = p10_virtual_data["y1"]
        p10v_y2 = p10_virtual_data["y2"]
        p10v_y3 = p10_virtual_data["y3"]
    else:
        p10v_x = None
        p10v_y1 = None
        p10v_y2 = None
        p10v_y3 = None
    finetune_split = p10_index["finetune_split"].to_numpy()
    ft_train_idx = np.where(finetune_split == "train")[0]
    ft_valid_idx = np.where(finetune_split == "valid")[0]
    ft_test_idx = np.where(finetune_split == "test")[0]
    if len(ft_train_idx) == 0 or len(ft_valid_idx) == 0 or len(ft_test_idx) == 0:
        raise RuntimeError(
            f"Invalid {args.subject_id} fine-tune split: train={len(ft_train_idx)}, valid={len(ft_valid_idx)}, test={len(ft_test_idx)}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")
    print(f"{args.subject_id} fine-tune windows: train={len(ft_train_idx)}, valid={len(ft_valid_idx)}, test={len(ft_test_idx)}")
    print(f"{args.subject_id} virtual fine-tune train windows: {p10_virtual_count if args.include_subject_virtual_in_finetune else 0}")

    # Stage 1 scalers from pretrained train domain.
    x_scaler1 = Scaler.fit(base_x[base_train_idx], axes=(0, 1))
    base_y1_flat = base_y1.reshape(len(base_x), -1)
    y_scaler1 = Scaler.fit(base_y1_flat[base_train_idx], axes=(0,))
    base_x1 = x_scaler1.transform(base_x)
    p10_x1 = x_scaler1.transform(p10_x)
    p10_y1_scaled = y_scaler1.transform(p10_y1.reshape(len(p10_x), -1))
    ft_x1 = p10_x1
    ft_y1_scaled = p10_y1_scaled
    ft_train_idx_stage1 = ft_train_idx
    ft_valid_idx_stage1 = ft_valid_idx
    if p10v_x is not None:
        p10v_x1 = x_scaler1.transform(p10v_x)
        p10v_y1_scaled = y_scaler1.transform(p10v_y1.reshape(len(p10v_x), -1))
        p10v_offset = len(p10_x1)
        ft_x1 = np.concatenate([p10_x1, p10v_x1], axis=0)
        ft_y1_scaled = np.concatenate([p10_y1_scaled, p10v_y1_scaled], axis=0)
        ft_train_idx_stage1 = np.concatenate([ft_train_idx, p10v_offset + np.arange(len(p10v_x1))])

    model1_base = load_state(instantiate_stage1(args), pretrained_dir / "stage1" / "best_model.pt", device)
    model1 = load_state(instantiate_stage1(args), pretrained_dir / "stage1" / "best_model.pt", device)
    if args.stage3_only_finetune:
        print("\nSkipping Stage 1 fine-tuning; using pretrained Stage 1 checkpoint.")
        pd.DataFrame(
            [{"epoch": 0, "train_loss": np.nan, "valid_loss": np.nan, "note": "stage3_only_finetune: pretrained checkpoint reused"}]
        ).to_csv(out / "stage1" / "train_log.csv", index=False)
    else:
        print("\nFine-tuning Stage 1")
        loader_train, loader_valid = make_loaders(ft_x1, ft_y1_scaled, ft_train_idx_stage1, ft_valid_idx_stage1, args.batch_size)
        model1, _ = train_model_seq(
            model1,
            loader_train,
            loader_valid,
            device,
            args.seq_len,
            args.max_epochs,
            args.patience,
            args.learning_rate,
            args.weight_decay,
            args.gradient_clip_norm,
            out / "stage1",
        )
    torch.save(model1.state_dict(), out / "stage1" / "best_model.pt")
    base_pred1 = y_scaler1.inverse(predict(model1_base, base_x1, device, args.batch_size)).reshape(len(base_x), args.seq_len, 12)
    p10_pred1 = y_scaler1.inverse(predict(model1, p10_x1, device, args.batch_size)).reshape(len(p10_x), args.seq_len, 12)
    if p10v_x is not None:
        p10v_pred1 = y_scaler1.inverse(predict(model1, p10v_x1, device, args.batch_size)).reshape(len(p10v_x), args.seq_len, 12)
    else:
        p10v_pred1 = None
    metrics1 = {"rmse_mm": rmse(p10_pred1[ft_test_idx], p10_y1[ft_test_idx]), "mae_mm": mae(p10_pred1[ft_test_idx], p10_y1[ft_test_idx]), "test_windows": int(len(ft_test_idx))}
    write_json(out / "stage1" / "test_metrics.json", metrics1)
    np.savez_compressed(
        out / "stage1" / "stage1_predictions.npz",
        pred_positions=p10_pred1.reshape(len(p10_x), args.seq_len, 4, 3),
        gt_positions=p10_y1.reshape(len(p10_x), args.seq_len, 4, 3),
        domain=np.full((len(p10_x),), "real"),
        sample_id=p10_data["sample_id"],
        subject_id=p10_data["subject_id"],
        trial_id=p10_data["trial_id"],
        cycle_id=p10_data["cycle_id"],
        split=finetune_split,
        position_names=np.asarray(stage1_names),
    )

    # Stage 2 scalers from pretrained train domain.
    base_stage2_input = np.concatenate([base_x, base_pred1], axis=-1)
    x_scaler2 = Scaler.fit(base_stage2_input[base_train_idx], axes=(0, 1))
    base_y2_flat = base_y2.reshape(len(base_x), -1)
    y_scaler2 = Scaler.fit(base_y2_flat[base_train_idx], axes=(0,))
    p10_stage2_input = np.concatenate([p10_x, p10_pred1], axis=-1)
    p10_x2 = x_scaler2.transform(p10_stage2_input)
    p10_y2_scaled = y_scaler2.transform(p10_y2.reshape(len(p10_x), -1))
    ft_x2 = p10_x2
    ft_y2_scaled = p10_y2_scaled
    ft_train_idx_stage2 = ft_train_idx
    ft_valid_idx_stage2 = ft_valid_idx
    if p10v_x is not None and p10v_pred1 is not None:
        p10v_stage2_input = np.concatenate([p10v_x, p10v_pred1], axis=-1)
        p10v_x2 = x_scaler2.transform(p10v_stage2_input)
        p10v_y2_scaled = y_scaler2.transform(p10v_y2.reshape(len(p10v_x), -1))
        p10v_offset = len(p10_x2)
        ft_x2 = np.concatenate([p10_x2, p10v_x2], axis=0)
        ft_y2_scaled = np.concatenate([p10_y2_scaled, p10v_y2_scaled], axis=0)
        ft_train_idx_stage2 = np.concatenate([ft_train_idx, p10v_offset + np.arange(len(p10v_x2))])

    model2_base = load_state(instantiate_stage2(args), pretrained_dir / "stage2" / "best_model.pt", device)
    model2 = load_state(instantiate_stage2(args), pretrained_dir / "stage2" / "best_model.pt", device)
    if args.stage3_only_finetune:
        print("\nSkipping Stage 2 fine-tuning; using pretrained Stage 2 checkpoint.")
        pd.DataFrame(
            [{"epoch": 0, "train_loss": np.nan, "valid_loss": np.nan, "note": "stage3_only_finetune: pretrained checkpoint reused"}]
        ).to_csv(out / "stage2" / "train_log.csv", index=False)
    else:
        print("\nFine-tuning Stage 2")
        loader_train, loader_valid = make_loaders(ft_x2, ft_y2_scaled, ft_train_idx_stage2, ft_valid_idx_stage2, args.batch_size)
        model2, _ = train_model_seq(
            model2,
            loader_train,
            loader_valid,
            device,
            args.seq_len,
            args.max_epochs,
            args.patience,
            args.learning_rate,
            args.weight_decay,
            args.gradient_clip_norm,
            out / "stage2",
        )
    torch.save(model2.state_dict(), out / "stage2" / "best_model.pt")
    base_x2 = x_scaler2.transform(base_stage2_input)
    base_pred2 = y_scaler2.inverse(predict(model2_base, base_x2, device, args.batch_size)).reshape(len(base_x), args.seq_len, 24)
    p10_pred2 = y_scaler2.inverse(predict(model2, p10_x2, device, args.batch_size)).reshape(len(p10_x), args.seq_len, 24)
    if p10v_x is not None:
        p10v_pred2 = y_scaler2.inverse(predict(model2, p10v_x2, device, args.batch_size)).reshape(len(p10v_x), args.seq_len, 24)
    else:
        p10v_pred2 = None
    metrics2 = {
        "rmse_mm": rmse(p10_pred2[ft_test_idx], p10_y2[ft_test_idx]),
        "mae_mm": mae(p10_pred2[ft_test_idx], p10_y2[ft_test_idx]),
        "mpjpe_mm": mpjpe(p10_pred2[ft_test_idx].reshape(-1, 8, 3), p10_y2[ft_test_idx].reshape(-1, 8, 3)),
        "test_windows": int(len(ft_test_idx)),
    }
    write_json(out / "stage2" / "test_metrics.json", metrics2)
    np.savez_compressed(
        out / "stage2" / "stage2_predictions.npz",
        pred_lower_joints=p10_pred2.reshape(len(p10_x), args.seq_len, 8, 3),
        gt_lower_joints=p10_y2.reshape(len(p10_x), args.seq_len, 8, 3),
        domain=np.full((len(p10_x),), "real"),
        sample_id=p10_data["sample_id"],
        subject_id=p10_data["subject_id"],
        trial_id=p10_data["trial_id"],
        cycle_id=p10_data["cycle_id"],
        split=finetune_split,
    )

    # Stage 3 scaler from pretrained train domain.
    base_stage3_input = np.concatenate([base_x, base_pred2], axis=-1)
    x_scaler3 = Scaler.fit(base_stage3_input[base_train_idx], axes=(0, 1))
    p10_stage3_input = np.concatenate([p10_x, p10_pred2], axis=-1)
    p10_x3 = x_scaler3.transform(p10_stage3_input)
    p10_y3_flat = p10_y3.reshape(len(p10_x), -1).astype(np.float32)
    ft_x3 = p10_x3
    ft_y3_flat = p10_y3_flat
    ft_train_idx_stage3 = ft_train_idx
    ft_valid_idx_stage3 = ft_valid_idx
    if p10v_x is not None and p10v_pred2 is not None:
        p10v_stage3_input = np.concatenate([p10v_x, p10v_pred2], axis=-1)
        p10v_x3 = x_scaler3.transform(p10v_stage3_input)
        p10v_y3_flat = p10v_y3.reshape(len(p10v_x), -1).astype(np.float32)
        p10v_offset = len(p10_x3)
        ft_x3 = np.concatenate([p10_x3, p10v_x3], axis=0)
        ft_y3_flat = np.concatenate([p10_y3_flat, p10v_y3_flat], axis=0)
        ft_train_idx_stage3 = np.concatenate([ft_train_idx, p10v_offset + np.arange(len(p10v_x3))])

    model3 = load_state(instantiate_stage3(args), pretrained_dir / "stage3" / "best_model.pt", device)
    print("\nFine-tuning Stage 3")
    loader_train, loader_valid = make_loaders(ft_x3, ft_y3_flat, ft_train_idx_stage3, ft_valid_idx_stage3, args.batch_size)
    model3, _ = train_model_seq(
        model3,
        loader_train,
        loader_valid,
        device,
        args.seq_len,
        args.max_epochs,
        args.patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        out / "stage3",
        loss_extra="rot6d_geo",
    )
    torch.save(model3.state_dict(), out / "stage3" / "best_model.pt")
    p10_pred3 = predict(model3, p10_x3, device, args.batch_size).reshape(len(p10_x), args.seq_len, 6, 6)
    p10_gt3 = p10_y3.reshape(len(p10_x), args.seq_len, 6, 6)
    geo_mean, geo_per = geodesic_deg(p10_pred3[ft_test_idx], p10_gt3[ft_test_idx])
    metrics3 = {
        "rot6d_rmse": rmse(p10_pred3[ft_test_idx], p10_gt3[ft_test_idx]),
        "rot6d_mae": mae(p10_pred3[ft_test_idx], p10_gt3[ft_test_idx]),
        "geodesic_error_deg": geo_mean,
        "per_joint_geodesic_error_deg": geo_per,
        "test_windows": int(len(ft_test_idx)),
    }
    write_json(out / "stage3" / "test_metrics.json", metrics3)
    with torch.no_grad():
        pred_R = rot6d_to_matrix(torch.tensor(p10_pred3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(p10_x), args.seq_len, 6, 3, 3)
        gt_R = rot6d_to_matrix(torch.tensor(p10_gt3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(p10_x), args.seq_len, 6, 3, 3)
    np.savez_compressed(
        out / "stage3" / "stage3_predictions.npz",
        pred_rot6d=p10_pred3,
        gt_rot6d=p10_gt3,
        pred_rotation_matrix=pred_R,
        gt_rotation_matrix=gt_R,
        domain=np.full((len(p10_x),), "real"),
        sample_id=p10_data["sample_id"],
        subject_id=p10_data["subject_id"],
        trial_id=p10_data["trial_id"],
        cycle_id=p10_data["cycle_id"],
        split=finetune_split,
        rotation_joint_names=np.asarray(ROTATION_NAMES),
    )

    pred_angles = rot6d_to_angles(p10_pred3, ROTATION_NAMES)
    overall4, per4 = angle_metrics(pred_angles[ft_test_idx], p10_angles[ft_test_idx], ANGLE_NAMES)
    write_json(out / "stage4" / "test_metrics.json", {"overall": overall4, "per_angle": per4})
    pd.DataFrame(per4).to_csv(out / "stage4" / "per_angle_metrics.csv", index=False)
    save_stage4_csv(
        out / "stage4" / "stage4_angle_predictions.csv",
        pred_angles[ft_test_idx],
        p10_angles[ft_test_idx],
        p10_data["sample_id"][ft_test_idx],
        p10_data["subject_id"][ft_test_idx],
        p10_data["trial_id"][ft_test_idx],
        p10_data["cycle_id"][ft_test_idx],
        ANGLE_NAMES,
    )
    np.savez_compressed(
        out / "stage4" / "stage4_angle_predictions.npz",
        pred_angles_deg=pred_angles[ft_test_idx],
        gt_angles_deg=p10_angles[ft_test_idx],
        angle_names=np.asarray(ANGLE_NAMES),
        sample_id=p10_data["sample_id"][ft_test_idx],
        subject_id=p10_data["subject_id"][ft_test_idx],
        trial_id=p10_data["trial_id"][ft_test_idx],
        cycle_id=p10_data["cycle_id"][ft_test_idx],
        split=finetune_split[ft_test_idx],
    )
    maybe_plot_stage4(out / "stage4", pred_angles[ft_test_idx], p10_angles[ft_test_idx], ANGLE_NAMES, f"{args.subject_id} fine-tuned Stage4 mean sagittal angles")

    p10_split_index.to_csv(out / "real_window_index_with_finetune_split.csv", index=False)
    p10_split_report.to_csv(out / f"{args.subject_id}_finetune_split_by_trial.csv", index=False)
    real_skipped.to_csv(out / "real_skipped_trials.csv", index=False)
    virtual_skipped.to_csv(out / "virtual_skipped_trials.csv", index=False)

    config = {
        "pretrained_dir": str(pretrained_dir),
        "output_dir": str(out),
        "subject_id": args.subject_id,
        "p10_finetune_ratio": args.p10_finetune_ratio,
        "finetune_seed": args.finetune_seed,
        "finetune_train_ratio": args.finetune_train_ratio,
        "finetune_valid_ratio": args.finetune_valid_ratio,
        "selected_trial_count": int((p10_split_report[["condition", "trial_id"]].drop_duplicates()).shape[0]),
        "stage1_label_set": args.stage1_label_set,
        "seq_len": args.seq_len,
        "stride": args.stride,
        "learning_rate": args.learning_rate,
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "base_train_windows_for_scalers": int(len(base_train_idx)),
        "finetune_train_windows": int(len(ft_train_idx)),
        "finetune_valid_windows": int(len(ft_valid_idx)),
        "finetune_test_windows": int(len(ft_test_idx)),
        "include_subject_virtual_in_finetune": bool(args.include_subject_virtual_in_finetune),
        "subject_virtual_finetune_train_windows": int(p10_virtual_count if args.include_subject_virtual_in_finetune else 0),
        "stage3_only_finetune": bool(args.stage3_only_finetune),
        "excluded_real_subjects": excluded_real_subjects,
        "excluded_virtual_subjects": excluded_virtual_subjects,
        "virtual_data_format": virtual_format,
    }
    write_json(out / "config_used.json", config)

    summary = f"""{args.subject_id} Fine-tuning From Mixed Real/Virtual Model

Pretrained model:
- {pretrained_dir}

Fine-tune output:
- {out}

Fine-tuning data:
- Subject: {args.subject_id}
- p10_finetune_ratio: {args.p10_finetune_ratio:.3f}
- Split unit: trial
- Fine-tune train/valid/test windows: {len(ft_train_idx)} / {len(ft_valid_idx)} / {len(ft_test_idx)}
- Fine-tune train/valid/test ratios: {args.finetune_train_ratio:.2f} / {args.finetune_valid_ratio:.2f} / {1.0 - args.finetune_train_ratio - args.finetune_valid_ratio:.2f}
- {args.subject_id} virtual windows added to fine-tune train: {p10_virtual_count if args.include_subject_virtual_in_finetune else 0}
- stage3_only_finetune: {args.stage3_only_finetune}

Settings:
- learning_rate: {args.learning_rate}
- max_epochs: {args.max_epochs}
- batch_size: {args.batch_size}
- base_train_windows_for_scalers: {len(base_train_idx)}

Test metrics on held-out {args.subject_id} fine-tune test trials:
- Stage1 RMSE: {metrics1['rmse_mm']:.4f} mm, MAE: {metrics1['mae_mm']:.4f} mm
- Stage2 RMSE: {metrics2['rmse_mm']:.4f} mm, MAE: {metrics2['mae_mm']:.4f} mm, MPJPE: {metrics2['mpjpe_mm']:.4f} mm
- Stage3 Rot6D RMSE: {metrics3['rot6d_rmse']:.6f}, geodesic: {metrics3['geodesic_error_deg']:.4f} deg
- Stage4 sagittal window RMSE: {overall4['overall_angle_rmse_deg']:.4f} deg, MAE: {overall4['overall_angle_mae_deg']:.4f} deg, PCC: {overall4['overall_angle_corr']:.4f}
"""
    (out / "experiment_summary.txt").write_text(summary, encoding="utf-8")
    print("\nDone.")
    print(summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--pretrained_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal")
    parser.add_argument("--virtual_data_root", default="data/pelvis_relative_virtual_imu_real_definition")
    parser.add_argument("--subject_id", default="P10")
    parser.add_argument("--p10_finetune_ratio", type=float, default=1.0)
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finetune_seed", type=int, default=1042)
    parser.add_argument("--finetune_train_ratio", type=float, default=0.70)
    parser.add_argument("--finetune_valid_ratio", type=float, default=0.15)
    parser.add_argument("--valid_ratio_remaining_real", type=float, default=0.15)
    parser.add_argument("--real_split_unit", choices=["window", "trial"], default="trial")
    parser.add_argument("--virtual_split_unit", choices=["window", "trial"], default="trial")
    parser.add_argument("--stage1_label_set", choices=["shank_foot", "knee_ankle"], default="knee_ankle")
    parser.add_argument("--exclude_real_subjects", default="P11")
    parser.add_argument("--exclude_virtual_subjects", default="P11")
    parser.add_argument("--exclude_test_subject_virtual", action="store_true")
    parser.add_argument("--include_subject_virtual_in_finetune", action="store_true")
    parser.add_argument(
        "--stage3_only_finetune",
        action="store_true",
        help="Reuse pretrained Stage 1/2 checkpoints and fine-tune only Stage 3.",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
