"""Run Stage1-Stage4 on processed single-gait-cycle NPZ samples.

This experiment reads data/processed_single_gait_cycle, uses one full gait cycle
as one temporal sample, and applies a patient-internal 70/15/15 split.

Input IMU feature per frame:
    n IMUs * (acc xyz + orientation matrix 3x3) = n * (3 + 9)

The NPZ orientation is currently quaternion_wxyz, so this script converts it to
3x3 orientation matrices before model input construction.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model_stage1 import Stage1TCNBiGRU
from model_stage2 import Stage2ResidualBiGRUAttention
from model_stage3 import Stage3TCNBiGRURot6D
from rotation_utils import rot6d_to_matrix


ANGLE_NAMES = [
    "left_hip_sagittal_angle_deg",
    "left_knee_sagittal_angle_deg",
    "left_ankle_sagittal_angle_deg",
    "right_hip_sagittal_angle_deg",
    "right_knee_sagittal_angle_deg",
    "right_ankle_sagittal_angle_deg",
]


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, axes: tuple[int, ...]) -> "Scaler":
        mean = np.nanmean(x, axis=axes, keepdims=False)
        std = np.nanstd(x, axis=axes, keepdims=False)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return (x * self.std + self.mean).astype(np.float32)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "mean_shape": list(self.mean.shape),
            "std_shape": list(self.std.shape),
            "mean_first": np.asarray(self.mean).reshape(-1)[:8].tolist(),
            "std_first": np.asarray(self.std).reshape(-1)[:8].tolist(),
        }


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def quaternion_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-8)
    w, x, y, z = [q[..., i] for i in range(4)]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    r[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    r[..., 0, 1] = 2.0 * (xy - wz)
    r[..., 0, 2] = 2.0 * (xz + wy)
    r[..., 1, 0] = 2.0 * (xy + wz)
    r[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    r[..., 1, 2] = 2.0 * (yz - wx)
    r[..., 2, 0] = 2.0 * (xz - wy)
    r[..., 2, 1] = 2.0 * (yz + wx)
    r[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return r


def build_imu_features(data: np.lib.npyio.NpzFile, selected_segments: list[str] | None = None) -> np.ndarray:
    acc = np.asarray(data["virtual_imu_acc"], dtype=np.float32)
    orientation = np.asarray(data["virtual_imu_orientation"], dtype=np.float32)
    segments = np.asarray(data["virtual_imu_acc_segments"]).astype(str).tolist()
    if selected_segments:
        missing = [seg for seg in selected_segments if seg not in segments]
        if missing:
            raise ValueError(f"missing requested IMU segments {missing}; available={segments}")
        indices = [segments.index(seg) for seg in selected_segments]
        acc = acc[:, indices, :]
        orientation = orientation[:, indices, :]
    fmt = str(np.asarray(data["virtual_imu_orientation_format"]).item())
    if fmt == "quaternion_wxyz":
        orientation_matrix = quaternion_wxyz_to_matrix(orientation)
    elif orientation.shape[-2:] == (3, 3):
        orientation_matrix = orientation
    else:
        raise ValueError(f"unsupported orientation format={fmt}, shape={orientation.shape}")
    if acc.shape[:2] != orientation_matrix.shape[:2]:
        raise ValueError(f"acc/orientation length mismatch: {acc.shape}, {orientation_matrix.shape}")
    features = np.concatenate([acc, orientation_matrix.reshape(acc.shape[0], acc.shape[1], 9)], axis=-1)
    features = features.reshape(acc.shape[0], -1).astype(np.float32)
    return features


def patient_internal_split(index: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subject, group in index.groupby("subject_id", sort=True):
        indices = group.index.to_numpy()
        rng.shuffle(indices)
        n = len(indices)
        n_train = max(1, int(math.floor(n * 0.70)))
        n_val = max(1, int(math.floor(n * 0.15)))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
        n_test = n - n_train - n_val
        if n_test < 1:
            n_test = 1
            n_train = max(1, n - n_val - n_test)
        split_for_idx = {}
        for i in indices[:n_train]:
            split_for_idx[int(i)] = "train"
        for i in indices[n_train : n_train + n_val]:
            split_for_idx[int(i)] = "valid"
        for i in indices[n_train + n_val :]:
            split_for_idx[int(i)] = "test"
        for idx, split in split_for_idx.items():
            row = index.loc[idx].copy()
            row["split"] = split
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(["subject_id", "condition", "trial_id", "cycle_id"]).reset_index(drop=True)
    return out


def load_samples(root: Path, split_index: pd.DataFrame, selected_imu_segments: list[str] | None = None) -> dict[str, Any]:
    xs, y1, y2, y3, angles = [], [], [], [], []
    sample_ids, subjects, conditions, trial_ids, cycle_ids, rel_paths = [], [], [], [], [], []
    pos_names = all_joint_names = rot_names = angle_names = None
    for row in split_index.itertuples(index=False):
        path = root / str(row.path)
        data = np.load(path, allow_pickle=True)
        x = build_imu_features(data, selected_imu_segments)
        pos = np.asarray(data["gt_positions"], dtype=np.float32)
        lower = np.asarray(data["gt_all_lower_joint_positions"], dtype=np.float32)
        rot = np.asarray(data["gt_rotation_6d"], dtype=np.float32)
        ang = np.asarray(data["gt_joint_angles"], dtype=np.float32)
        if x.shape[0] != 53 or x.shape[1] % 12 != 0:
            raise ValueError(f"{path}: expected x [53, 12*n_imus], got {x.shape}")
        if pos.shape != (53, 4, 3):
            raise ValueError(f"{path}: expected gt_positions [53,4,3], got {pos.shape}")
        if lower.shape != (53, 8, 3):
            raise ValueError(f"{path}: expected gt_all_lower_joint_positions [53,8,3], got {lower.shape}")
        if rot.shape != (53, 6, 6):
            raise ValueError(f"{path}: expected gt_rotation_6d [53,6,6], got {rot.shape}")
        if ang.shape != (53, 6):
            raise ValueError(f"{path}: expected gt_joint_angles [53,6], got {ang.shape}")
        xs.append(x)
        y1.append(pos.reshape(53, 12))
        y2.append(lower.reshape(53, 24))
        y3.append(rot.reshape(53, 36))
        angles.append(ang)
        sample_ids.append(str(row.sample_id))
        subjects.append(str(row.subject_id))
        conditions.append(str(row.condition))
        trial_ids.append(str(row.trial_id))
        cycle_ids.append(int(row.cycle_id))
        rel_paths.append(str(row.path))
        if pos_names is None:
            pos_names = np.asarray(data["gt_position_feature_names"]).astype(str).tolist()
            all_joint_names = np.asarray(data["gt_all_lower_joint_names"]).astype(str).tolist()
            rot_names = np.asarray(data["gt_rotation_6d_names"]).astype(str).tolist()
            angle_names = np.asarray(data["gt_joint_angle_names"]).astype(str).tolist()
    return {
        "x": np.stack(xs).astype(np.float32),
        "y1": np.stack(y1).astype(np.float32),
        "y2": np.stack(y2).astype(np.float32),
        "y3": np.stack(y3).astype(np.float32),
        "angles": np.stack(angles).astype(np.float32),
        "sample_id": np.asarray(sample_ids),
        "subject_id": np.asarray(subjects),
        "condition": np.asarray(conditions),
        "trial_id": np.asarray(trial_ids),
        "cycle_id": np.asarray(cycle_ids),
        "path": np.asarray(rel_paths),
        "position_names": pos_names,
        "all_lower_joint_names": all_joint_names,
        "rotation_names": rot_names,
        "angle_names": angle_names,
    }


def make_loaders(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, valid_idx: np.ndarray, batch_size: int) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(ArrayDataset(x[train_idx], y[train_idx]), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(ArrayDataset(x[valid_idx], y[valid_idx]), batch_size=batch_size, shuffle=False)
    return train_loader, valid_loader


def forward_model(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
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
                pred6 = pred.view(pred.shape[0], 53, 6, 6).reshape(-1, 6, 6)
                gt6 = yb.view(yb.shape[0], 53, 6, 6).reshape(-1, 6, 6)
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


def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(torch.tensor(x, dtype=torch.float32), batch_size=batch_size, shuffle=False)
    outs = []
    model.eval()
    model.to(device)
    with torch.no_grad():
        for xb in loader:
            outs.append(forward_model(model, xb.to(device)).detach().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.nanmean(np.abs(a - b)))


def mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.nanmean(np.linalg.norm(pred - gt, axis=-1)))


def geodesic_deg(pred_rot6d: np.ndarray, gt_rot6d: np.ndarray) -> tuple[float, dict[str, float]]:
    pred_t = torch.tensor(pred_rot6d.reshape(-1, 6, 6), dtype=torch.float32)
    gt_t = torch.tensor(gt_rot6d.reshape(-1, 6, 6), dtype=torch.float32)
    with torch.no_grad():
        pred_R = rot6d_to_matrix(pred_t)
        gt_R = rot6d_to_matrix(gt_t)
        rel = pred_R.transpose(-1, -2) @ gt_R
        trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        err = torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6))
        err_deg = torch.rad2deg(err).numpy().reshape(-1, 6)
    names = ["left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]
    return float(np.nanmean(err_deg)), {name: float(np.nanmean(err_deg[:, i])) for i, name in enumerate(names)}


def signed_angle_yz(from_xyz: np.ndarray, to_xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(from_xyz[..., [1, 2]], dtype=np.float64)
    b = np.asarray(to_xyz[..., [1, 2]], dtype=np.float64)
    if a.ndim == 1:
        a = np.broadcast_to(a, b.shape)
    if b.ndim == 1:
        b = np.broadcast_to(b, a.shape)
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1) & (na > eps) & (nb > eps)
    dot = np.sum(a[valid] * b[valid], axis=1) / (na[valid] * nb[valid])
    cross = (a[valid, 0] * b[valid, 1] - a[valid, 1] * b[valid, 0]) / (na[valid] * nb[valid])
    out[valid] = np.degrees(np.arctan2(cross, np.clip(dot, -1.0, 1.0)))
    return out.astype(np.float32)


def rot6d_to_angles(rot6d: np.ndarray, rotation_names: list[str]) -> np.ndarray:
    n, t, j, d = rot6d.shape
    assert d == 6
    with torch.no_grad():
        r = rot6d_to_matrix(torch.tensor(rot6d.reshape(-1, j, 6), dtype=torch.float32)).numpy()
    r = r.reshape(n, t, j, 3, 3)
    idx = {name: i for i, name in enumerate(rotation_names)}
    out = np.full((n, t, 6), np.nan, dtype=np.float32)
    pelvis_down = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n * t, 3))
    for side, offset in (("left", 0), ("right", 3)):
        r_hip = r[:, :, idx[f"{side}_hip"]]
        r_knee = r[:, :, idx[f"{side}_knee"]]
        r_ankle = r[:, :, idx[f"{side}_ankle"]]
        r_thigh = r_hip
        r_shank = r_thigh @ r_knee
        r_foot = r_shank @ r_ankle
        thigh = r_thigh[:, :, :, 2].reshape(n * t, 3)
        shank = r_shank[:, :, :, 2].reshape(n * t, 3)
        foot = r_foot[:, :, :, 2].reshape(n * t, 3)
        out[:, :, offset + 0] = signed_angle_yz(pelvis_down, thigh).reshape(n, t)
        out[:, :, offset + 1] = np.abs(signed_angle_yz(thigh, shank).reshape(n, t))
        out[:, :, offset + 2] = signed_angle_yz(shank, foot).reshape(n, t)
    return out


def angle_metrics(pred: np.ndarray, gt: np.ndarray, names: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per = []
    for i, name in enumerate(names):
        p = pred[..., i].reshape(-1)
        g = gt[..., i].reshape(-1)
        mask = np.isfinite(p) & np.isfinite(g)
        corr = float(np.corrcoef(p[mask], g[mask])[0, 1]) if np.sum(mask) > 2 else float("nan")
        per.append(
            {
                "angle": name,
                "rmse_deg": rmse(p[mask], g[mask]),
                "mae_deg": mae(p[mask], g[mask]),
                "pearson_corr": corr,
                "max_abs_error_deg": float(np.nanmax(np.abs(p[mask] - g[mask]))),
            }
        )
    p_all = pred.reshape(-1)
    g_all = gt.reshape(-1)
    mask_all = np.isfinite(p_all) & np.isfinite(g_all)
    overall = {
        "overall_angle_rmse_deg": rmse(p_all[mask_all], g_all[mask_all]),
        "overall_angle_mae_deg": mae(p_all[mask_all], g_all[mask_all]),
        "overall_angle_corr": float(np.corrcoef(p_all[mask_all], g_all[mask_all])[0, 1]) if np.sum(mask_all) > 2 else float("nan"),
        "num_values": int(np.sum(mask_all)),
    }
    return overall, per


def save_stage4_csv(
    path: Path,
    pred: np.ndarray,
    gt: np.ndarray,
    sample_ids: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    cycle_ids: np.ndarray,
    names: list[str],
) -> None:
    rows = []
    n, t, _ = pred.shape
    for i in range(n):
        for frame in range(t):
            row = {
                "sample_id": sample_ids[i],
                "subject_id": subjects[i],
                "trial_id": trial_ids[i],
                "cycle_id": int(cycle_ids[i]),
                "cycle_frame": frame,
            }
            for j, name in enumerate(names):
                row[f"pred_{name}"] = float(pred[i, frame, j])
                row[f"gt_{name}"] = float(gt[i, frame, j])
                row[f"error_{name}"] = float(pred[i, frame, j] - gt[i, frame, j])
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def maybe_plot_stage4(out_dir: Path, pred: np.ndarray, gt: np.ndarray, names: list[str], title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        (out_dir / "plot_warning.txt").write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        return
    mean_pred = np.nanmean(pred, axis=0)
    mean_gt = np.nanmean(gt, axis=0)
    x = np.linspace(0.0, 100.0, pred.shape[1])
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    for i, ax in enumerate(axes.ravel()):
        ax.plot(x, mean_gt[:, i], label="GT", color="black", linewidth=1.6)
        ax.plot(x, mean_pred[:, i], label="Pred", color="#d62728", linewidth=1.4)
        ax.set_title(names[i].replace("_sagittal_angle_deg", ""))
        ax.set_ylabel("deg")
        ax.grid(True, alpha=0.25)
    axes[-1, 0].set_xlabel("gait cycle (%)")
    axes[-1, 1].set_xlabel("gait cycle (%)")
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_dir / "stage4_mean_angle_trajectory.png", dpi=180)
    plt.close(fig)


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    root = Path(args.data_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("stage1", "stage2", "stage3", "stage4"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(root / "sample_index.csv")
    split_index = patient_internal_split(index, args.seed)
    split_index.to_csv(out / "sample_index_with_patient_internal_split.csv", index=False)
    split_report = split_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index()
    split_report.to_csv(out / "split_report_by_subject.csv", index=False)

    selected_imu_segments = args.imu_segments if args.imu_segments else None
    data = load_samples(root, split_index, selected_imu_segments=selected_imu_segments)
    imu_input_dim = int(data["x"].shape[-1])
    n_imus = imu_input_dim // 12
    split = split_index["split"].to_numpy()
    train_idx = np.where(split == "train")[0]
    valid_idx = np.where(split == "valid")[0]
    test_idx = np.where(split == "test")[0]
    print(f"Loaded {len(split)} single-cycle samples: train={len(train_idx)}, valid={len(valid_idx)}, test={len(test_idx)}")
    print("Shapes:")
    print(f"  IMU input: {data['x'].shape} = [N,53,{imu_input_dim}]")
    print(f"  Stage1 label: {data['y1'].shape} = [N,53,12]")
    print(f"  Stage2 label: {data['y2'].shape} = [N,53,24]")
    print(f"  Stage3 label: {data['y3'].shape} = [N,53,36]")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    config = {
        "experiment": "single_gait_cycle_4imu_acc_orientation_patient_internal_split_w53",
        "data_root": str(root),
        "output_dir": str(out),
        "seed": args.seed,
        "split": "patient-internal random 70/15/15 by gait-cycle sample",
        "imu_segments": selected_imu_segments or "all",
        "input_definition": f"{n_imus} virtual IMUs * (3 acc + 3x3 orientation matrix) = {imu_input_dim}D per frame",
        "sequence_length": 53,
        "stage1": {"input_dim": imu_input_dim, "output_dim": 53 * 12, "label": "gt_positions full gait-cycle trajectory"},
        "stage2": {"input_dim": imu_input_dim + 12, "output_dim": 53 * 24, "input": "stage1 prediction per frame + IMU"},
        "stage3": {"input_dim": imu_input_dim + 24, "output_dim": 53 * 36, "input": "stage2 prediction per frame + IMU"},
        "training": {
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "gradient_clip_norm": args.gradient_clip_norm,
        },
    }
    write_json(out / "config_used.json", config)

    # Stage 1
    x_scaler1 = Scaler.fit(data["x"][train_idx], axes=(0, 1))
    y1_flat = data["y1"].reshape(len(split), -1)
    y_scaler1 = Scaler.fit(y1_flat[train_idx], axes=(0,))
    x1 = x_scaler1.transform(data["x"])
    y1 = y_scaler1.transform(y1_flat)
    model1 = Stage1TCNBiGRU(
        input_dim=imu_input_dim,
        output_dim=53 * 12,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )
    print("\nStage 1 training")
    train_loader, valid_loader = make_loaders(x1, y1, train_idx, valid_idx, args.batch_size)
    model1, _ = train_model(
        model1,
        train_loader,
        valid_loader,
        device,
        args.max_epochs,
        args.patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        out / "stage1",
    )
    torch.save(model1.state_dict(), out / "stage1" / "best_model.pt")
    pred1_scaled = predict(model1, x1, device, args.batch_size)
    pred1 = y_scaler1.inverse(pred1_scaled).reshape(len(split), 53, 12)
    gt1 = data["y1"]
    metrics1 = {
        "unit": "mm",
        "rmse": rmse(pred1[test_idx], gt1[test_idx]),
        "mae": mae(pred1[test_idx], gt1[test_idx]),
        "test_samples": int(len(test_idx)),
        "input_shape": [53, imu_input_dim],
        "output_shape": [53, 12],
    }
    write_json(out / "stage1" / "test_metrics.json", metrics1)
    np.savez_compressed(
        out / "stage1" / "stage1_predictions.npz",
        pred_positions=pred1.reshape(len(split), 53, 4, 3),
        gt_positions=gt1.reshape(len(split), 53, 4, 3),
        split=split,
        sample_id=data["sample_id"],
        subject_id=data["subject_id"],
        trial_id=data["trial_id"],
        cycle_id=data["cycle_id"],
        position_names=np.asarray(data["position_names"]),
    )

    # Stage 2
    stage2_input_raw = np.concatenate([data["x"], pred1], axis=-1)
    assert stage2_input_raw.shape[-1] == imu_input_dim + 12
    x_scaler2 = Scaler.fit(stage2_input_raw[train_idx], axes=(0, 1))
    y2_flat = data["y2"].reshape(len(split), -1)
    y_scaler2 = Scaler.fit(y2_flat[train_idx], axes=(0,))
    x2 = x_scaler2.transform(stage2_input_raw)
    y2 = y_scaler2.transform(y2_flat)
    model2 = Stage2ResidualBiGRUAttention(
        input_dim=imu_input_dim + 12,
        output_dim=53 * 24,
        projection_dim=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
    )
    print("\nStage 2 training")
    train_loader, valid_loader = make_loaders(x2, y2, train_idx, valid_idx, args.batch_size)
    model2, _ = train_model(
        model2,
        train_loader,
        valid_loader,
        device,
        args.max_epochs,
        args.patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        out / "stage2",
    )
    torch.save(model2.state_dict(), out / "stage2" / "best_model.pt")
    pred2_scaled = predict(model2, x2, device, args.batch_size)
    pred2 = y_scaler2.inverse(pred2_scaled).reshape(len(split), 53, 24)
    gt2 = data["y2"]
    metrics2 = {
        "unit": "mm",
        "rmse": rmse(pred2[test_idx], gt2[test_idx]),
        "mae": mae(pred2[test_idx], gt2[test_idx]),
        "mpjpe": mpjpe(pred2[test_idx].reshape(-1, 8, 3), gt2[test_idx].reshape(-1, 8, 3)),
        "test_samples": int(len(test_idx)),
        "input_shape": [53, imu_input_dim + 12],
        "output_shape": [53, 24],
    }
    write_json(out / "stage2" / "test_metrics.json", metrics2)
    np.savez_compressed(
        out / "stage2" / "stage2_predictions.npz",
        pred_lower_joints=pred2.reshape(len(split), 53, 8, 3),
        gt_lower_joints=gt2.reshape(len(split), 53, 8, 3),
        split=split,
        sample_id=data["sample_id"],
        subject_id=data["subject_id"],
        trial_id=data["trial_id"],
        cycle_id=data["cycle_id"],
        joint_names=np.asarray(data["all_lower_joint_names"]),
    )

    # Stage 3
    stage3_input_raw = np.concatenate([data["x"], pred2], axis=-1)
    assert stage3_input_raw.shape[-1] == imu_input_dim + 24
    x_scaler3 = Scaler.fit(stage3_input_raw[train_idx], axes=(0, 1))
    y3_flat = data["y3"].reshape(len(split), -1)
    x3 = x_scaler3.transform(stage3_input_raw)
    # Keep Rot6D output in its native representation so the geodesic term is
    # computed on valid 6D rotation vectors, not on standardized pseudo-vectors.
    y3 = y3_flat.astype(np.float32)
    model3 = Stage3TCNBiGRURot6D(
        input_dim=imu_input_dim + 24,
        output_dim=53 * 36,
        tcn_channels=args.tcn_channels,
        gru_hidden_size=args.gru_hidden_size,
        dropout=args.dropout,
        readout="attention",
    )
    print("\nStage 3 training")
    train_loader, valid_loader = make_loaders(x3, y3, train_idx, valid_idx, args.batch_size)
    model3, _ = train_model(
        model3,
        train_loader,
        valid_loader,
        device,
        args.max_epochs,
        args.patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        out / "stage3",
        loss_extra="rot6d_geo",
    )
    torch.save(model3.state_dict(), out / "stage3" / "best_model.pt")
    pred3_scaled = predict(model3, x3, device, args.batch_size)
    pred3 = pred3_scaled.reshape(len(split), 53, 6, 6)
    gt3 = data["y3"].reshape(len(split), 53, 6, 6)
    geo_mean, geo_per = geodesic_deg(pred3[test_idx], gt3[test_idx])
    metrics3 = {
        "rot6d_rmse": rmse(pred3[test_idx], gt3[test_idx]),
        "rot6d_mae": mae(pred3[test_idx], gt3[test_idx]),
        "geodesic_error_deg": geo_mean,
        "per_joint_geodesic_error_deg": geo_per,
        "test_samples": int(len(test_idx)),
        "input_shape": [53, imu_input_dim + 24],
        "output_shape": [53, 36],
        "rotation_names": data["rotation_names"],
    }
    write_json(out / "stage3" / "test_metrics.json", metrics3)
    with torch.no_grad():
        pred_R = rot6d_to_matrix(torch.tensor(pred3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(split), 53, 6, 3, 3)
        gt_R = rot6d_to_matrix(torch.tensor(gt3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(split), 53, 6, 3, 3)
    np.savez_compressed(
        out / "stage3" / "stage3_predictions.npz",
        pred_rot6d=pred3,
        gt_rot6d=gt3,
        pred_rotation_matrix=pred_R,
        gt_rotation_matrix=gt_R,
        split=split,
        sample_id=data["sample_id"],
        subject_id=data["subject_id"],
        trial_id=data["trial_id"],
        cycle_id=data["cycle_id"],
        rotation_joint_names=np.asarray(data["rotation_names"]),
    )

    # Stage 4
    pred_angles = rot6d_to_angles(pred3, data["rotation_names"])
    gt_angles = data["angles"]
    overall4, per4 = angle_metrics(pred_angles[test_idx], gt_angles[test_idx], ANGLE_NAMES)
    write_json(out / "stage4" / "test_metrics.json", {"overall": overall4, "per_angle": per4})
    pd.DataFrame(per4).to_csv(out / "stage4" / "per_angle_metrics.csv", index=False)
    save_stage4_csv(
        out / "stage4" / "stage4_angle_predictions.csv",
        pred_angles[test_idx],
        gt_angles[test_idx],
        data["sample_id"][test_idx],
        data["subject_id"][test_idx],
        data["trial_id"][test_idx],
        data["cycle_id"][test_idx],
        ANGLE_NAMES,
    )
    np.savez_compressed(
        out / "stage4" / "stage4_angle_predictions.npz",
        pred_angles_deg=pred_angles[test_idx],
        gt_angles_deg=gt_angles[test_idx],
        angle_names=np.asarray(ANGLE_NAMES),
        sample_id=data["sample_id"][test_idx],
        subject_id=data["subject_id"][test_idx],
        trial_id=data["trial_id"][test_idx],
        cycle_id=data["cycle_id"][test_idx],
    )
    maybe_plot_stage4(out / "stage4", pred_angles[test_idx], gt_angles[test_idx], ANGLE_NAMES, "Stage4 mean sagittal angles on test gait cycles")

    rng = np.random.default_rng(args.seed)
    one_indices = []
    for subject in sorted(np.unique(data["subject_id"][test_idx]), key=lambda s: int(str(s)[1:])):
        candidates = test_idx[data["subject_id"][test_idx] == subject]
        one_indices.append(int(rng.choice(candidates)))
    one_indices_np = np.asarray(one_indices, dtype=int)
    one_overall, one_per = angle_metrics(pred_angles[one_indices_np], gt_angles[one_indices_np], ANGLE_NAMES)
    write_json(
        out / "stage4" / "one_random_test_cycle_per_patient_metrics.json",
        {
            "selection_rule": "one random sample from each patient's test split",
            "selected_sample_ids": data["sample_id"][one_indices_np].tolist(),
            "overall": one_overall,
            "per_angle": one_per,
        },
    )
    pd.DataFrame(
        {
            "sample_id": data["sample_id"][one_indices_np],
            "subject_id": data["subject_id"][one_indices_np],
            "condition": data["condition"][one_indices_np],
            "trial_id": data["trial_id"][one_indices_np],
            "cycle_id": data["cycle_id"][one_indices_np],
            "path": data["path"][one_indices_np],
        }
    ).to_csv(out / "stage4" / "one_random_test_cycle_per_patient_selection.csv", index=False)

    summary = f"""Single Gait Cycle Stage1-Stage4 Experiment

Data root: {root}
Output dir: {out}

Split:
- Mode: patient-internal random 70/15/15 by gait-cycle samples
- Seed: {args.seed}
- Total samples: {len(split)}
- Train samples: {len(train_idx)}
- Valid samples: {len(valid_idx)}
- Test samples: {len(test_idx)}
- Each sample is one full gait cycle of 53 frames.
- Additionally saved one random test gait cycle per patient metrics.

Input:
- IMU segments: {selected_imu_segments or 'all'}
- Per IMU: acc xyz + quaternion_wxyz converted to orientation matrix 3x3
- Per-frame input dim: {n_imus} * (3 + 9) = {imu_input_dim}

Stage dimensions:
- Stage1: [53, {imu_input_dim}] -> [53, 12]
- Stage2: [53, {imu_input_dim + 12}] = IMU {imu_input_dim} + Stage1 pred 12 -> [53, 24]
- Stage3: [53, {imu_input_dim + 24}] = IMU {imu_input_dim} + Stage2 pred 24 -> [53, 36]
- Stage4: Stage3 6D rotations -> sagittal HIP/KNEE/ANKLE angles

Test metrics:
- Stage1 RMSE: {metrics1['rmse']:.4f} mm, MAE: {metrics1['mae']:.4f} mm
- Stage2 RMSE: {metrics2['rmse']:.4f} mm, MAE: {metrics2['mae']:.4f} mm, MPJPE: {metrics2['mpjpe']:.4f} mm
- Stage3 Rot6D RMSE: {metrics3['rot6d_rmse']:.6f}, geodesic: {metrics3['geodesic_error_deg']:.4f} deg
- Stage4 overall RMSE: {overall4['overall_angle_rmse_deg']:.4f} deg, MAE: {overall4['overall_angle_mae_deg']:.4f} deg, PCC: {overall4['overall_angle_corr']:.4f}
- Stage4 one random test cycle per patient RMSE: {one_overall['overall_angle_rmse_deg']:.4f} deg, MAE: {one_overall['overall_angle_mae_deg']:.4f} deg, PCC: {one_overall['overall_angle_corr']:.4f}

Important note:
- The train/valid/test split is performed within each patient, not by patient-level holdout.
- Training uses the GT stored in each NPZ sample. The script does not require a separate Mocap file lookup during training.
- Stage4 GT uses gt_joint_angles stored in the same single-gait-cycle NPZ files.
"""
    (out / "experiment_summary.txt").write_text(summary, encoding="utf-8")

    print("\nDone.")
    print(summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/processed_single_gait_cycle")
    parser.add_argument("--output_dir", default="real_results/single_gait_cycle_4imu_acc_orientation_patient_internal_split_w53")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--imu_segments", nargs="*", default=None, help="Optional IMU segment names, e.g. left_shank right_shank.")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
