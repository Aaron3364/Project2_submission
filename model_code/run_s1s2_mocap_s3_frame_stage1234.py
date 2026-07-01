"""Train Stage1-Stage4 from S1/S2 IMU in mocap pelvis/S3 frame.

Input data root:
    data/processed_s1s2_mocap_s3_frame_gravity_removed

Each input frame is:
    S1/S2 shank IMU * (linear acceleration xyz + orientation matrix 3x3)
    = 2 * (3 + 9) = 24D

The data directory contains full trial-level NPZ files. This script aligns
labels from existing mocap CSV files using ``rotation_frame_index_float`` from
the source aligned CSV, creates sliding windows, and trains Stage1-Stage4.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from model_stage1 import Stage1TCNBiGRU
from model_stage2 import Stage2ResidualBiGRUAttention
from model_stage3 import Stage3TCNBiGRURot6D
from rotation_utils import rot6d_to_matrix
from run_single_gait_cycle_stage1234 import (
    ANGLE_NAMES,
    ArrayDataset,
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
    write_json,
)


STAGE1_NAMES = ["Lshank", "Rshank", "Lfeet", "Rfeet"]
STAGE1_KNEE_ANKLE_NAMES = ["left_knee", "right_knee", "left_ankle", "right_ankle"]
STAGE2_NAMES = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot"]
ROTATION_NAMES = ["left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]


def stage1_names_for_set(stage1_label_set: str) -> list[str]:
    if stage1_label_set == "shank_foot":
        return list(STAGE1_NAMES)
    if stage1_label_set == "knee_ankle":
        return list(STAGE1_KNEE_ANKLE_NAMES)
    raise ValueError(f"Unsupported stage1_label_set={stage1_label_set!r}")


def make_loaders(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, valid_idx: np.ndarray, batch_size: int) -> tuple[DataLoader, DataLoader]:
    return (
        DataLoader(ArrayDataset(x[train_idx], y[train_idx]), batch_size=batch_size, shuffle=True),
        DataLoader(ArrayDataset(x[valid_idx], y[valid_idx]), batch_size=batch_size, shuffle=False),
    )


def forward_model(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)


def train_model_seq(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
    seq_len: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    stage_dir: Path,
    loss_extra: str | None = None,
) -> tuple[nn.Module, list[dict[str, float]]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_state = None
    best_val = float("inf")
    best_epoch = -1
    stale = 0
    logs: list[dict[str, float]] = []
    model.to(device)
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = forward_model(model, xb)
            loss = F.mse_loss(pred, yb)
            if loss_extra == "rot6d_geo":
                pred6 = pred.view(pred.shape[0], seq_len, 6, 6).reshape(-1, 6, 6)
                gt6 = yb.view(yb.shape[0], seq_len, 6, 6).reshape(-1, 6, 6)
                pred_R = rot6d_to_matrix(pred6)
                gt_R = rot6d_to_matrix(gt6)
                rel = pred_R.transpose(-1, -2) @ gt_R
                trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                geo = torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)).mean()
                loss = loss + 0.05 * geo
            loss.backward()
            if gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu().item()))
        model.eval()
        valid_losses = []
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = forward_model(model, xb)
                valid_losses.append(float(F.mse_loss(pred, yb).detach().cpu().item()))
        train_loss = float(np.mean(train_losses))
        valid_loss = float(np.mean(valid_losses))
        logs.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        print(f"epoch {epoch:03d}: train_loss={train_loss:.6f}, val_loss={valid_loss:.6f}")
        if valid_loss < best_val - 1e-7:
            best_val = valid_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    pd.DataFrame(logs).to_csv(stage_dir / "train_log.csv", index=False)
    return model, logs


def scalar(data: np.lib.npyio.NpzFile, key: str, default: Any = "") -> Any:
    if key not in data.files:
        return default
    val = data[key]
    try:
        return val.item()
    except Exception:
        return val


def build_trial_index(root: Path) -> pd.DataFrame:
    rows = []
    for rel in [p.strip() for p in (root / "all_samples.txt").read_text(encoding="utf-8").splitlines() if p.strip()]:
        data = np.load(root / rel, allow_pickle=True)
        rows.append(
            {
                "subject_id": str(scalar(data, "subject_id", Path(rel).parts[1])),
                "condition": str(scalar(data, "condition", Path(rel).parts[0])),
                "trial_id": str(scalar(data, "trial_id", Path(rel).stem.split("_")[0])),
                "rows": int(data["S1_linear_acc_in_S3_mocap"].shape[0]),
                "fs": float(scalar(data, "fs", 100.0)),
                "path": rel,
                "source_csv": str(scalar(data, "source_csv", "")),
            }
        )
    return pd.DataFrame(rows)


def interp_columns(frame: pd.DataFrame, x_col: str, columns: list[str], query_x: np.ndarray) -> np.ndarray:
    x = pd.to_numeric(frame[x_col], errors="coerce").to_numpy(dtype=np.float64)
    out = np.empty((len(query_x), len(columns)), dtype=np.float32)
    order = np.argsort(x)
    x = x[order]
    for i, col in enumerate(columns):
        y = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)[order]
        mask = np.isfinite(x) & np.isfinite(y)
        if np.sum(mask) < 2:
            raise ValueError(f"not enough finite values for {col}")
        out[:, i] = np.interp(query_x, x[mask], y[mask]).astype(np.float32)
    return out


def query_for_label_frame(frame: pd.DataFrame, x_col: str, query_frame_idx: np.ndarray) -> np.ndarray:
    label_x = pd.to_numeric(frame[x_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_label = label_x[np.isfinite(label_x)]
    finite_query = query_frame_idx[np.isfinite(query_frame_idx)]
    if len(finite_label) == 0 or len(finite_query) == 0:
        return query_frame_idx

    query_inside_label_range = (
        float(np.nanmin(finite_query)) >= float(np.nanmin(finite_label))
        and float(np.nanmax(finite_query)) <= float(np.nanmax(finite_label))
    )
    if query_inside_label_range:
        return query_frame_idx

    # Some generated labels, especially rotation-6D files, use local frame_index
    # 0..N-1 while the virtual IMU keeps the absolute mocap frame number.
    # If the rows are one-to-one, use the label's own frame coordinate to avoid
    # np.interp clamping every query to the first/last row.
    if len(label_x) == len(query_frame_idx):
        return label_x.astype(np.float64)

    return query_frame_idx


def load_label_arrays(
    subject: str,
    condition: str,
    trial: str,
    query_frame_idx: np.ndarray,
    stage1_label_set: str = "shank_foot",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = Path("Yan_Stroke Experiment Data") / subject / "patient_kinematics"
    base_alt = Path("Yan_Stroke Experiment Data") / subject / "Patient Kinematics"
    trial_condition = "with_cane" if trial[6:8] == "01" else "without_cane" if trial[6:8] == "02" else condition
    conditions = [condition]
    if trial_condition not in conditions:
        conditions.append(trial_condition)
    pos_candidates: list[Path] = []
    lower_candidates: list[Path] = []
    rot_candidates: list[Path] = []
    for cond in conditions:
        pos_candidates.extend([
            Path("data") / "all_subject_pelvis_relative_coordinates" / subject / cond / f"{trial}_pelvis_relative_coordinates.csv",
            Path("all_subject_pelvis_relative_coordinates") / subject / cond / f"{trial}_pelvis_relative_coordinates.csv",
            base / "pelvis_relative_coordinates" / cond / f"{trial}_pelvis_relative_coordinates.csv",
            base_alt / "pelvis_relative_coordinates" / cond / f"{trial}_pelvis_relative_coordinates.csv",
        ])
        lower_candidates.extend([
            Path("data") / "all_subject_all_lower_joint_gt" / subject / cond / f"{trial}_all_lower_joint_gt.csv",
            Path("all_subject_all_lower_joint_gt") / subject / cond / f"{trial}_all_lower_joint_gt.csv",
            base / "all_lower_joint_gt" / cond / f"{trial}_all_lower_joint_gt.csv",
            base_alt / "all_lower_joint_gt" / cond / f"{trial}_all_lower_joint_gt.csv",
        ])
        rot_candidates.extend([
            Path("data") / "all_subject_lower_limb_rotation_6d" / subject / cond / f"{trial}_lower_limb_rotation_6d.csv",
            Path("all_subject_lower_limb_rotation_6d") / subject / cond / f"{trial}_lower_limb_rotation_6d.csv",
            base / "all_lower_limb_rotation_6d" / cond / f"{trial}_lower_limb_rotation_6d.csv",
            base_alt / "all_lower_limb_rotation_6d" / cond / f"{trial}_lower_limb_rotation_6d.csv",
        ])
    pos_path = next((p for p in pos_candidates if p.exists()), None)
    lower_path = next((p for p in lower_candidates if p.exists()), None)
    rot_path = next((p for p in rot_candidates if p.exists()), None)
    if pos_path is None or lower_path is None or rot_path is None:
        missing = []
        if pos_path is None:
            missing.extend(str(p) for p in pos_candidates)
        if lower_path is None:
            missing.extend(str(p) for p in lower_candidates)
        if rot_path is None:
            missing.extend(str(p) for p in rot_candidates)
        raise FileNotFoundError(f"missing labels for {subject}/{condition}/{trial}: {missing}")

    pos_df = pd.read_csv(pos_path)
    lower_df = pd.read_csv(lower_path)
    rot_df = pd.read_csv(rot_path)
    if stage1_label_set == "shank_foot":
        pos_cols = [f"{name}_pelvis_{axis}_mm" for name in STAGE1_NAMES for axis in ("x", "y", "z")]
        y1 = interp_columns(pos_df, "frame", pos_cols, query_for_label_frame(pos_df, "frame", query_frame_idx))
    elif stage1_label_set == "knee_ankle":
        pos_cols = [
            f"all_lower_joint_gt_{name}_pelvis_{axis}_mm"
            for name in STAGE1_KNEE_ANKLE_NAMES
            for axis in ("x", "y", "z")
        ]
        y1 = interp_columns(lower_df, "frame", pos_cols, query_for_label_frame(lower_df, "frame", query_frame_idx))
    else:
        raise ValueError(f"Unsupported stage1_label_set={stage1_label_set!r}")
    lower_cols = [f"all_lower_joint_gt_{name}_pelvis_{axis}_mm" for name in STAGE2_NAMES for axis in ("x", "y", "z")]
    rot_cols = [f"{name}_rot6d_{i}" for name in ROTATION_NAMES for i in range(6)]
    y2 = interp_columns(lower_df, "frame", lower_cols, query_for_label_frame(lower_df, "frame", query_frame_idx))
    y3 = interp_columns(rot_df, "frame_index", rot_cols, query_for_label_frame(rot_df, "frame_index", query_frame_idx))
    return y1.astype(np.float32), y2.astype(np.float32), y3.astype(np.float32)


def build_trial_features_and_labels(
    root: Path,
    rel: str,
    stage1_label_set: str = "shank_foot",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(root / rel, allow_pickle=True)
    source_csv = Path(str(scalar(data, "source_csv", "")))
    n = data["S1_linear_acc_in_S3_mocap"].shape[0]
    if "frame" in data.files:
        query_idx = np.asarray(data["frame"], dtype=np.float64)
    else:
        if not source_csv.exists():
            raise FileNotFoundError(f"source_csv not found for {rel}: {source_csv}")
        source = pd.read_csv(source_csv)
        if "rotation_frame_index_float" in source.columns:
            query_idx = pd.to_numeric(source["rotation_frame_index_float"], errors="coerce").to_numpy(dtype=np.float64)
        elif "frame" in source.columns:
            query_idx = pd.to_numeric(source["frame"], errors="coerce").to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"{rel}: neither NPZ frame nor source rotation_frame_index_float/frame is available")
    if len(query_idx) != n:
        raise ValueError(f"{rel}: source query length {len(query_idx)} != npz length {n}")
    x = np.concatenate(
        [
            np.asarray(data["S1_linear_acc_in_S3_mocap"], dtype=np.float32),
            np.asarray(data["R_pelvis_left_shank"], dtype=np.float32).reshape(n, 9),
            np.asarray(data["S2_linear_acc_in_S3_mocap"], dtype=np.float32),
            np.asarray(data["R_pelvis_right_shank"], dtype=np.float32).reshape(n, 9),
        ],
        axis=-1,
    ).astype(np.float32)
    if x.shape[1] != 24:
        raise ValueError(f"{rel}: expected input dim 24, got {x.shape}")
    subject = str(scalar(data, "subject_id"))
    condition = str(scalar(data, "condition"))
    trial = str(scalar(data, "trial_id"))
    y1, y2, y3 = load_label_arrays(subject, condition, trial, query_idx, stage1_label_set)
    gt_angles = rot6d_to_angles(y3.reshape(1, n, 6, 6), ROTATION_NAMES)[0]
    return x, y1, y2, y3, gt_angles.astype(np.float32)


def patient_internal_window_split(index: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subject, group in index.groupby("subject_id", sort=True):
        indices = group.index.to_numpy()
        rng.shuffle(indices)
        n = len(indices)
        n_train = max(1, int(math.floor(n * 0.70)))
        n_valid = max(1, int(math.floor(n * 0.15)))
        if n_train + n_valid >= n:
            n_valid = max(1, n - n_train - 1)
        n_test = n - n_train - n_valid
        if n_test < 1:
            n_test = 1
            n_train = max(1, n - n_valid - n_test)
        split_map = {}
        for i in indices[:n_train]:
            split_map[int(i)] = "train"
        for i in indices[n_train : n_train + n_valid]:
            split_map[int(i)] = "valid"
        for i in indices[n_train + n_valid :]:
            split_map[int(i)] = "test"
        for idx, split in split_map.items():
            row = index.loc[idx].copy()
            row["split"] = split
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["subject_id", "trial_id", "window_start"]).reset_index(drop=True)


def _split_counts(n: int) -> tuple[int, int, int]:
    if n <= 1:
        return n, 0, 0
    if n == 2:
        return 1, 0, 1
    n_train = max(1, int(math.floor(n * 0.70)))
    n_valid = max(1, int(math.floor(n * 0.15)))
    if n_train + n_valid >= n:
        n_valid = max(1, n - n_train - 1)
    n_test = n - n_train - n_valid
    if n_test < 1:
        n_test = 1
        n_train = max(1, n - n_valid - n_test)
    return n_train, n_valid, n_test


def patient_internal_trial_split(index: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subject, group in index.groupby("subject_id", sort=True):
        trials = group[["condition", "trial_id"]].drop_duplicates().reset_index(drop=True)
        order = np.arange(len(trials))
        rng.shuffle(order)
        n_train, n_valid, _ = _split_counts(len(order))
        split_by_trial: dict[tuple[str, str], str] = {}
        for i in order[:n_train]:
            row = trials.iloc[int(i)]
            split_by_trial[(str(row["condition"]), str(row["trial_id"]))] = "train"
        for i in order[n_train : n_train + n_valid]:
            row = trials.iloc[int(i)]
            split_by_trial[(str(row["condition"]), str(row["trial_id"]))] = "valid"
        for i in order[n_train + n_valid :]:
            row = trials.iloc[int(i)]
            split_by_trial[(str(row["condition"]), str(row["trial_id"]))] = "test"
        for _, row in group.iterrows():
            out_row = row.copy()
            out_row["split"] = split_by_trial[(str(row["condition"]), str(row["trial_id"]))]
            rows.append(out_row)
    return pd.DataFrame(rows).sort_values(["subject_id", "trial_id", "window_start"]).reset_index(drop=True)


def build_window_dataset(
    root: Path,
    seq_len: int,
    stride: int,
    seed: int,
    split_unit: str = "window",
    stage1_label_set: str = "shank_foot",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    trial_index = build_trial_index(root)
    xs, y1s, y2s, y3s, angles = [], [], [], [], []
    rows = []
    skipped = []
    for trial_row in trial_index.itertuples(index=False):
        try:
            x, y1, y2, y3, ang = build_trial_features_and_labels(root, str(trial_row.path), stage1_label_set)
        except Exception as exc:
            skipped.append({**trial_row._asdict(), "skip_reason": str(exc)})
            continue
        n = x.shape[0]
        for start in range(0, n - seq_len + 1, stride):
            end = start + seq_len
            sample_id = f"{trial_row.subject_id}_{trial_row.condition}_{trial_row.trial_id}_w{start:05d}"
            xs.append(x[start:end])
            y1s.append(y1[start:end])
            y2s.append(y2[start:end])
            y3s.append(y3[start:end])
            angles.append(ang[start:end])
            rows.append(
                {
                    "sample_id": sample_id,
                    "subject_id": trial_row.subject_id,
                    "condition": trial_row.condition,
                    "trial_id": trial_row.trial_id,
                    "window_start": start,
                    "window_end": end,
                    "path": trial_row.path,
                }
            )
    if not xs:
        raise RuntimeError("No windows were built")
    raw_index = pd.DataFrame(rows)
    if split_unit == "window":
        window_index = patient_internal_window_split(raw_index, seed)
    elif split_unit == "trial":
        window_index = patient_internal_trial_split(raw_index, seed)
    else:
        raise ValueError(f"Unsupported split_unit={split_unit!r}; expected 'window' or 'trial'.")
    order = [rows.index(next(r for r in rows if r["sample_id"] == sid)) for sid in window_index["sample_id"]]
    data = {
        "x": np.stack([xs[i] for i in order]).astype(np.float32),
        "y1": np.stack([y1s[i] for i in order]).astype(np.float32),
        "y2": np.stack([y2s[i] for i in order]).astype(np.float32),
        "y3": np.stack([y3s[i] for i in order]).astype(np.float32),
        "angles": np.stack([angles[i] for i in order]).astype(np.float32),
        "sample_id": window_index["sample_id"].astype(str).to_numpy(),
        "subject_id": window_index["subject_id"].astype(str).to_numpy(),
        "condition": window_index["condition"].astype(str).to_numpy(),
        "trial_id": window_index["trial_id"].astype(str).to_numpy(),
        "cycle_id": window_index["window_start"].astype(int).to_numpy(),
        "path": window_index["path"].astype(str).to_numpy(),
    }
    return data, window_index, pd.DataFrame(skipped)


def save_cache(path: Path, data: dict[str, Any], window_index: pd.DataFrame, skipped: pd.DataFrame) -> None:
    np.savez_compressed(
        path,
        x=data["x"],
        y1=data["y1"],
        y2=data["y2"],
        y3=data["y3"],
        angles=data["angles"],
        sample_id=data["sample_id"],
        subject_id=data["subject_id"],
        condition=data["condition"],
        trial_id=data["trial_id"],
        cycle_id=data["cycle_id"],
        path=data["path"],
        window_index_json=window_index.to_json(orient="records", force_ascii=False),
        skipped_json=skipped.to_json(orient="records", force_ascii=False),
    )


def load_cache(path: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    from io import StringIO

    z = np.load(path, allow_pickle=True)
    data = {
        "x": z["x"].astype(np.float32),
        "y1": z["y1"].astype(np.float32),
        "y2": z["y2"].astype(np.float32),
        "y3": z["y3"].astype(np.float32),
        "angles": z["angles"].astype(np.float32),
        "sample_id": z["sample_id"].astype(str),
        "subject_id": z["subject_id"].astype(str),
        "condition": z["condition"].astype(str),
        "trial_id": z["trial_id"].astype(str),
        "cycle_id": z["cycle_id"].astype(int),
        "path": z["path"].astype(str),
    }
    return (
        data,
        pd.read_json(StringIO(str(z["window_index_json"].item())), orient="records"),
        pd.read_json(StringIO(str(z["skipped_json"].item())), orient="records"),
    )


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    random.seed(args.seed)
    root = Path(args.data_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("stage1", "stage2", "stage3", "stage4"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    stage1_names = stage1_names_for_set(args.stage1_label_set)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"s1s2_mocap_s3_frame_{args.stage1_label_set}_w{args.seq_len}_s{args.stride}_seed{args.seed}_{args.split_unit}split.npz"
    if args.rebuild_cache or not cache_path.exists():
        print(f"Preparing cache: {cache_path}")
        data, window_index, skipped = build_window_dataset(root, args.seq_len, args.stride, args.seed, args.split_unit, args.stage1_label_set)
        save_cache(cache_path, data, window_index, skipped)
    else:
        print(f"Loading cache: {cache_path}")
        data, window_index, skipped = load_cache(cache_path)

    window_index.to_csv(out / "window_index_with_patient_internal_split.csv", index=False)
    skipped.to_csv(out / "skipped_trials.csv", index=False)
    window_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(
        out / "split_report_by_subject.csv", index=False
    )

    split = window_index["split"].to_numpy()
    train_idx = np.where(split == "train")[0]
    valid_idx = np.where(split == "valid")[0]
    test_idx = np.where(split == "test")[0]
    seq_len = int(args.seq_len)
    print(f"Loaded windows: train={len(train_idx)}, valid={len(valid_idx)}, test={len(test_idx)}, total={len(split)}")
    print(f"Shapes: x={data['x'].shape}, y1={data['y1'].shape}, y2={data['y2'].shape}, y3={data['y3'].shape}")
    assert data["x"].shape[1:] == (seq_len, 24)
    assert data["y1"].shape[1:] == (seq_len, 12)
    assert data["y2"].shape[1:] == (seq_len, 24)
    assert data["y3"].shape[1:] == (seq_len, 36)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")
    write_json(
        out / "config_used.json",
        {
            "data_root": str(root),
            "output_dir": str(out),
            "input_definition": "S1/S2 * (linear_acc xyz + R_pelvis_shank 3x3) = 24D",
            "split": f"patient-internal random 70/15/15 by {args.split_unit}",
            "seq_len": seq_len,
            "stride": args.stride,
            "seed": args.seed,
            "stage1": {"input_dim": 24, "output_dim": seq_len * 12, "label_set": args.stage1_label_set, "labels": stage1_names},
            "stage2": {"input_dim": 36, "output_dim": seq_len * 24, "labels": STAGE2_NAMES},
            "stage3": {"input_dim": 48, "output_dim": seq_len * 36, "labels": ROTATION_NAMES},
            "training": vars(args),
        },
    )

    # Stage 1
    x_scaler1 = Scaler.fit(data["x"][train_idx], axes=(0, 1))
    y1_flat = data["y1"].reshape(len(split), -1)
    y_scaler1 = Scaler.fit(y1_flat[train_idx], axes=(0,))
    x1 = x_scaler1.transform(data["x"])
    y1 = y_scaler1.transform(y1_flat)
    model1 = Stage1TCNBiGRU(
        input_dim=24,
        output_dim=seq_len * 12,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )
    print("\nStage 1 training")
    train_loader, valid_loader = make_loaders(x1, y1, train_idx, valid_idx, args.batch_size)
    model1, _ = train_model_seq(model1, train_loader, valid_loader, device, seq_len, args.max_epochs, args.patience, args.learning_rate, args.weight_decay, args.gradient_clip_norm, out / "stage1")
    torch.save(model1.state_dict(), out / "stage1" / "best_model.pt")
    pred1 = y_scaler1.inverse(predict(model1, x1, device, args.batch_size)).reshape(len(split), seq_len, 12)
    metrics1 = {"unit": "mm", "rmse": rmse(pred1[test_idx], data["y1"][test_idx]), "mae": mae(pred1[test_idx], data["y1"][test_idx]), "test_samples": int(len(test_idx)), "input_shape": [seq_len, 24], "output_shape": [seq_len, 12]}
    write_json(out / "stage1" / "test_metrics.json", metrics1)
    np.savez_compressed(out / "stage1" / "stage1_predictions.npz", pred_positions=pred1.reshape(len(split), seq_len, 4, 3), gt_positions=data["y1"].reshape(len(split), seq_len, 4, 3), split=split, sample_id=data["sample_id"], subject_id=data["subject_id"], trial_id=data["trial_id"], cycle_id=data["cycle_id"], position_names=np.asarray(stage1_names))

    # Stage 2
    stage2_input_raw = np.concatenate([data["x"], pred1], axis=-1)
    assert stage2_input_raw.shape[-1] == 36
    x_scaler2 = Scaler.fit(stage2_input_raw[train_idx], axes=(0, 1))
    y2_flat = data["y2"].reshape(len(split), -1)
    y_scaler2 = Scaler.fit(y2_flat[train_idx], axes=(0,))
    x2 = x_scaler2.transform(stage2_input_raw)
    y2 = y_scaler2.transform(y2_flat)
    model2 = Stage2ResidualBiGRUAttention(36, seq_len * 24, projection_dim=args.tcn_channels, gru_hidden_size=args.gru_hidden_size, dropout=args.dropout)
    print("\nStage 2 training")
    train_loader, valid_loader = make_loaders(x2, y2, train_idx, valid_idx, args.batch_size)
    model2, _ = train_model_seq(model2, train_loader, valid_loader, device, seq_len, args.max_epochs, args.patience, args.learning_rate, args.weight_decay, args.gradient_clip_norm, out / "stage2")
    torch.save(model2.state_dict(), out / "stage2" / "best_model.pt")
    pred2 = y_scaler2.inverse(predict(model2, x2, device, args.batch_size)).reshape(len(split), seq_len, 24)
    metrics2 = {"unit": "mm", "rmse": rmse(pred2[test_idx], data["y2"][test_idx]), "mae": mae(pred2[test_idx], data["y2"][test_idx]), "mpjpe": mpjpe(pred2[test_idx].reshape(-1, 8, 3), data["y2"][test_idx].reshape(-1, 8, 3)), "test_samples": int(len(test_idx)), "input_shape": [seq_len, 36], "output_shape": [seq_len, 24]}
    write_json(out / "stage2" / "test_metrics.json", metrics2)
    np.savez_compressed(out / "stage2" / "stage2_predictions.npz", pred_lower_joints=pred2.reshape(len(split), seq_len, 8, 3), gt_lower_joints=data["y2"].reshape(len(split), seq_len, 8, 3), split=split, sample_id=data["sample_id"], subject_id=data["subject_id"], trial_id=data["trial_id"], cycle_id=data["cycle_id"], joint_names=np.asarray(STAGE2_NAMES))

    # Stage 3
    stage3_input_raw = np.concatenate([data["x"], pred2], axis=-1)
    assert stage3_input_raw.shape[-1] == 48
    x_scaler3 = Scaler.fit(stage3_input_raw[train_idx], axes=(0, 1))
    x3 = x_scaler3.transform(stage3_input_raw)
    y3 = data["y3"].reshape(len(split), -1).astype(np.float32)
    model3 = Stage3TCNBiGRURot6D(
        input_dim=48,
        output_dim=seq_len * 36,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )
    print("\nStage 3 training")
    train_loader, valid_loader = make_loaders(x3, y3, train_idx, valid_idx, args.batch_size)
    model3, _ = train_model_seq(model3, train_loader, valid_loader, device, seq_len, args.max_epochs, args.patience, args.learning_rate, args.weight_decay, args.gradient_clip_norm, out / "stage3", loss_extra="rot6d_geo")
    torch.save(model3.state_dict(), out / "stage3" / "best_model.pt")
    pred3 = predict(model3, x3, device, args.batch_size).reshape(len(split), seq_len, 6, 6)
    gt3 = data["y3"].reshape(len(split), seq_len, 6, 6)
    geo_mean, geo_per = geodesic_deg(pred3[test_idx], gt3[test_idx])
    metrics3 = {"rot6d_rmse": rmse(pred3[test_idx], gt3[test_idx]), "rot6d_mae": mae(pred3[test_idx], gt3[test_idx]), "geodesic_error_deg": geo_mean, "per_joint_geodesic_error_deg": geo_per, "test_samples": int(len(test_idx)), "input_shape": [seq_len, 48], "output_shape": [seq_len, 36], "rotation_names": ROTATION_NAMES}
    write_json(out / "stage3" / "test_metrics.json", metrics3)
    with torch.no_grad():
        pred_R = rot6d_to_matrix(torch.tensor(pred3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(split), seq_len, 6, 3, 3)
        gt_R = rot6d_to_matrix(torch.tensor(gt3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(split), seq_len, 6, 3, 3)
    np.savez_compressed(out / "stage3" / "stage3_predictions.npz", pred_rot6d=pred3, gt_rot6d=gt3, pred_rotation_matrix=pred_R, gt_rotation_matrix=gt_R, split=split, sample_id=data["sample_id"], subject_id=data["subject_id"], trial_id=data["trial_id"], cycle_id=data["cycle_id"], rotation_joint_names=np.asarray(ROTATION_NAMES))

    # Stage 4
    pred_angles = rot6d_to_angles(pred3, ROTATION_NAMES)
    gt_angles = data["angles"]
    overall4, per4 = angle_metrics(pred_angles[test_idx], gt_angles[test_idx], ANGLE_NAMES)
    write_json(out / "stage4" / "test_metrics.json", {"overall": overall4, "per_angle": per4})
    pd.DataFrame(per4).to_csv(out / "stage4" / "per_angle_metrics.csv", index=False)
    save_stage4_csv(out / "stage4" / "stage4_angle_predictions.csv", pred_angles[test_idx], gt_angles[test_idx], data["sample_id"][test_idx], data["subject_id"][test_idx], data["trial_id"][test_idx], data["cycle_id"][test_idx], ANGLE_NAMES)
    np.savez_compressed(out / "stage4" / "stage4_angle_predictions.npz", pred_angles_deg=pred_angles[test_idx], gt_angles_deg=gt_angles[test_idx], angle_names=np.asarray(ANGLE_NAMES), sample_id=data["sample_id"][test_idx], subject_id=data["subject_id"][test_idx], trial_id=data["trial_id"][test_idx], cycle_id=data["cycle_id"][test_idx])
    maybe_plot_stage4(out / "stage4", pred_angles[test_idx], gt_angles[test_idx], ANGLE_NAMES, "S1/S2 mocap S3-frame Stage4 mean sagittal angles")

    summary = f"""S1/S2 Mocap S3-Frame Stage1-Stage4 Experiment

Data root: {root}
Output dir: {out}

Input:
- Sensors: S1=left shank, S2=right shank.
- Per-frame input: 2 * (linear acceleration xyz + R_pelvis_shank 3x3) = 24D.
- Acc fields: S1/S2_linear_acc_in_S3_mocap.
- Orientation fields: R_pelvis_left_shank / R_pelvis_right_shank.

Windowing and split:
- Window length: {seq_len}
- Stride: {args.stride}
- Split: patient-internal random 70/15/15 by {args.split_unit}.
- Train / valid / test windows: {len(train_idx)} / {len(valid_idx)} / {len(test_idx)}
- Total windows: {len(split)}
- Skipped trials: {len(skipped)}

Stage dimensions:
- Stage1: [{seq_len}, 24] -> [{seq_len}, 12] ({args.stage1_label_set}: {", ".join(stage1_names)})
- Stage2: [{seq_len}, 36] -> [{seq_len}, 24]
- Stage3: [{seq_len}, 48] -> [{seq_len}, 36]
- Stage4: Stage3 6D rotations -> sagittal HIP/KNEE/ANKLE angles.

Test metrics:
- Stage1 RMSE: {metrics1['rmse']:.4f} mm, MAE: {metrics1['mae']:.4f} mm
- Stage2 RMSE: {metrics2['rmse']:.4f} mm, MAE: {metrics2['mae']:.4f} mm, MPJPE: {metrics2['mpjpe']:.4f} mm
- Stage3 Rot6D RMSE: {metrics3['rot6d_rmse']:.6f}, geodesic: {metrics3['geodesic_error_deg']:.4f} deg
- Stage4 overall RMSE: {overall4['overall_angle_rmse_deg']:.4f} deg, MAE: {overall4['overall_angle_mae_deg']:.4f} deg, PCC: {overall4['overall_angle_corr']:.4f}
"""
    (out / "experiment_summary.txt").write_text(summary, encoding="utf-8")
    print("\nDone.")
    print(summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/processed_s1s2_mocap_s3_frame_gravity_removed")
    parser.add_argument("--output_dir", default="real_results/s1s2_mocap_s3_frame_gravity_removed_stage1234_w120")
    parser.add_argument("--cache_dir", default="real_results/_prepared_caches")
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_unit", choices=["window", "trial"], default="window")
    parser.add_argument("--stage1_label_set", choices=["shank_foot", "knee_ankle"], default="shank_foot")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
