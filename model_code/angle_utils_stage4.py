"""Utilities for Stage 4 sagittal-angle evaluation."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
import pandas as pd
import torch

from compute_sagittal_angles import compute_sagittal_joint_angles
from rotation_utils import rot6d_to_matrix


ANGLE_NAMES = (
    "left_hip_flexion_extension",
    "right_hip_flexion_extension",
    "left_knee_flexion_extension",
    "right_knee_flexion_extension",
    "left_ankle_dorsiflexion_plantarflexion",
    "right_ankle_dorsiflexion_plantarflexion",
)

DIRECT_ANGLE_COLUMNS = {
    "left_hip_flexion_extension": "left_hip_sagittal_angle_deg",
    "right_hip_flexion_extension": "right_hip_sagittal_angle_deg",
    "left_knee_flexion_extension": "left_knee_sagittal_angle_deg",
    "right_knee_flexion_extension": "right_knee_sagittal_angle_deg",
    "left_ankle_dorsiflexion_plantarflexion": "left_ankle_sagittal_angle_deg",
    "right_ankle_dorsiflexion_plantarflexion": "right_ankle_sagittal_angle_deg",
}


def load_stage3_predictions(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Stage 3 prediction file not found: {path}")
    with np.load(path, allow_pickle=True) as data:
        files = set(data.files)
        if "pred_rotation_matrix" in files:
            pred_R = np.asarray(data["pred_rotation_matrix"], dtype=np.float32)
        elif "pred_rot6d" in files:
            pred_rot6d = np.asarray(data["pred_rot6d"], dtype=np.float32)
            n_targets = pred_rot6d.shape[1] // 6
            pred_R = rot6d_to_matrix(torch.tensor(pred_rot6d.reshape(pred_rot6d.shape[0], n_targets, 6))).numpy()
        else:
            raise KeyError(f"{path} must contain pred_rotation_matrix or pred_rot6d. Available: {sorted(files)}")

        gt_R = None
        if "gt_rotation_matrix" in files:
            gt_R = np.asarray(data["gt_rotation_matrix"], dtype=np.float32)
        elif "gt_rot6d" in files:
            gt_rot6d = np.asarray(data["gt_rot6d"], dtype=np.float32)
            n_targets = gt_rot6d.shape[1] // 6
            gt_R = rot6d_to_matrix(torch.tensor(gt_rot6d.reshape(gt_rot6d.shape[0], n_targets, 6))).numpy()

        names = np.asarray(data["rotation_joint_names"]).astype(str).tolist() if "rotation_joint_names" in files else []
        return {
            "pred_rotation_matrix": pred_R,
            "gt_rotation_matrix": gt_R,
            "timestamps": np.asarray(data["timestamps"], dtype=float) if "timestamps" in files else np.full(pred_R.shape[0], np.nan),
            "frame_index": np.asarray(data["frame_index"], dtype=np.int64) if "frame_index" in files else (np.asarray(data["frame_indices"], dtype=np.int64) if "frame_indices" in files else np.full(pred_R.shape[0], -1)),
            "frame_indices": np.asarray(data["frame_indices"], dtype=np.int64) if "frame_indices" in files else (np.asarray(data["frame_index"], dtype=np.int64) if "frame_index" in files else np.full(pred_R.shape[0], -1)),
            "trial_id": np.asarray(data["trial_id"]).astype(str) if "trial_id" in files else np.array(["unknown"] * pred_R.shape[0]),
            "source_file": np.asarray(data["source_file"]).astype(str) if "source_file" in files else np.array([""] * pred_R.shape[0]),
            "rotation_joint_names": names,
        }


def check_rotation_matrices(rotation_matrices: np.ndarray, name: str = "rotation_matrix") -> list[str]:
    warnings: list[str] = []
    if rotation_matrices.ndim != 4 or rotation_matrices.shape[-2:] != (3, 3):
        warnings.append(f"{name} expected [T, J, 3, 3], got {rotation_matrices.shape}")
        return warnings
    eye = np.eye(3)
    ortho = rotation_matrices @ np.swapaxes(rotation_matrices, -1, -2)
    ortho_err = np.nanmax(np.abs(ortho - eye))
    det = np.linalg.det(rotation_matrices)
    det_err = np.nanmax(np.abs(det - 1.0))
    if ortho_err > 1e-3:
        warnings.append(f"{name} orthogonality max error is {ortho_err:.6g}")
    if det_err > 1e-3:
        warnings.append(f"{name} determinant max |det-1| is {det_err:.6g}")
    return warnings


def signed_angle_yz_deg(from_xyz: np.ndarray, to_xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    from_yz = np.asarray(from_xyz[..., [1, 2]], dtype=float)
    to_yz = np.asarray(to_xyz[..., [1, 2]], dtype=float)
    angle = np.full(from_yz.shape[0], np.nan, dtype=float)
    finite = np.isfinite(from_yz).all(axis=1) & np.isfinite(to_yz).all(axis=1)
    from_norm = np.linalg.norm(from_yz, axis=1)
    to_norm = np.linalg.norm(to_yz, axis=1)
    valid = finite & (from_norm > eps) & (to_norm > eps)
    dot = np.sum(from_yz[valid] * to_yz[valid], axis=1) / (from_norm[valid] * to_norm[valid])
    cross = (
        from_yz[valid, 0] * to_yz[valid, 1]
        - from_yz[valid, 1] * to_yz[valid, 0]
    ) / (from_norm[valid] * to_norm[valid])
    angle[valid] = np.degrees(np.arctan2(cross, np.clip(dot, -1.0, 1.0)))
    return angle


def compute_lower_limb_sagittal_angles(
    rotation_matrices: np.ndarray,
    rotation_joint_names: list[str],
    config: dict[str, Any],
) -> np.ndarray:
    representation_type = str(config.get("rotation_representation_type", "joint_relative"))
    if representation_type == "segment_global":
        required_segments = {"pelvis", "left_thigh", "right_thigh", "left_shank", "right_shank", "left_foot", "right_foot"}
        available = set(map(str, rotation_joint_names))
        if not required_segments.issubset(available):
            raise ValueError(
                "Stage 3 output contains only 6 joint rotations. Cannot compute segment parent-child relative "
                "rotations unless full segment rotations are provided."
            )
        raise NotImplementedError("segment_global Stage 4 extraction is not implemented for this experiment.")
    if representation_type != "joint_relative":
        raise ValueError("rotation_representation_type must be 'joint_relative' or 'segment_global'.")

    name_to_idx = {name: idx for idx, name in enumerate(rotation_joint_names)}
    mapping = config.get("rotation_mapping", {})
    required = {
        "left_hip": mapping.get("left_hip", "left_hip"),
        "left_knee": mapping.get("left_knee", "left_knee"),
        "left_ankle": mapping.get("left_ankle", "left_ankle"),
        "right_hip": mapping.get("right_hip", "right_hip"),
        "right_knee": mapping.get("right_knee", "right_knee"),
        "right_ankle": mapping.get("right_ankle", "right_ankle"),
    }
    missing = [value for value in required.values() if value not in name_to_idx]
    if missing:
        raise ValueError(
            "Cannot compute Stage 4 sagittal angles. Missing rotation targets: "
            + ", ".join(missing)
            + f". Available rotation_joint_names: {rotation_joint_names}"
        )
    signs = config.get("angle_extraction", {}).get("sign_convention", {}) or {}
    out = np.full((rotation_matrices.shape[0], len(ANGLE_NAMES)), np.nan, dtype=float)
    pelvis_down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), (rotation_matrices.shape[0], 3))

    for side, col_offset in (("left", 0), ("right", 1)):
        R_thigh = rotation_matrices[:, name_to_idx[required[f"{side}_hip"]]]
        R_knee = rotation_matrices[:, name_to_idx[required[f"{side}_knee"]]]
        R_ankle = rotation_matrices[:, name_to_idx[required[f"{side}_ankle"]]]
        R_shank = R_thigh @ R_knee
        R_foot = R_shank @ R_ankle
        thigh_long = R_thigh[:, :, 2]
        shank_long = R_shank[:, :, 2]
        foot_long = R_foot[:, :, 2]

        hip_name = f"{side}_hip_flexion_extension"
        knee_name = f"{side}_knee_flexion_extension"
        ankle_name = f"{side}_ankle_dorsiflexion_plantarflexion"
        out[:, col_offset] = signs.get(hip_name, 1) * signed_angle_yz_deg(pelvis_down, thigh_long)
        out[:, 2 + col_offset] = signs.get(knee_name, 1) * np.abs(signed_angle_yz_deg(thigh_long, shank_long))
        out[:, 4 + col_offset] = signs.get(ankle_name, 1) * signed_angle_yz_deg(shank_long, foot_long)
    return out


def find_mocap_angle_candidates(root: str | Path = ".") -> list[Path]:
    root = Path(root)
    keywords = re.compile(r"(P7|with_cane|cane|sagittal|yz|hip|knee|ankle|joint_angle|lower_joint|mocap|angle|xyz_axes)", re.IGNORECASE)
    exclude = re.compile(r"(without_cane|no_cane|other subject)", re.IGNORECASE)
    candidates = []
    for path in root.rglob("*"):
        text = str(path)
        if path.is_file() and keywords.search(text) and not exclude.search(text):
            if path.suffix.lower() in {".csv", ".npz", ".json", ".pkl", ".txt", ".md"}:
                candidates.append(path)
    return sorted(candidates, key=lambda p: ("P7" not in str(p), "sagittal" not in str(p).lower(), len(str(p))))


def infer_trial_name(path: Path) -> str:
    match = re.search(r"hemi\d+", path.stem, flags=re.IGNORECASE)
    return match.group(0) if match else path.stem


def load_or_compute_mocap_direct_angles(config: dict[str, Any], report_lines: list[str]) -> pd.DataFrame:
    explicit = config.get("mocap_angle_gt_path")
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"mocap_angle_gt_path does not exist: {path}")
        report_lines.append(f"Loaded explicit Mocap angle GT: {path}")
        return pd.read_csv(path)

    candidates = find_mocap_angle_candidates(".")
    report_lines.append("Mocap direct angle candidate files:")
    report_lines.extend(f"  {path}" for path in candidates[:30])
    report_lines.append("No explicit Mocap direct angle file was selected; computing from all_lower_joint_gt with compute_sagittal_angles.py logic.")

    root = Path(config.get("all_lower_joint_gt_root", ""))
    if not root.exists():
        raise FileNotFoundError(
            "Cannot find P7 Mocap direct sagittal joint angle file. Please specify "
            "mocap_angle_gt_path in config_stage4.yaml or provide the previous angle computation result."
        )
    rows: list[pd.DataFrame] = []
    for path in sorted(root.rglob(config.get("all_lower_joint_gt_pattern", "*_all_lower_joint_gt.csv"))):
        df = pd.read_csv(path)
        angles = compute_sagittal_joint_angles(df, sample_rate=120.0)
        trial = infer_trial_name(path)
        angles.insert(0, "trial_id", trial)
        if "time" in df.columns:
            angles["timestamp"] = df["time"].to_numpy(dtype=float) - float(df["time"].iloc[0])
        else:
            angles["timestamp"] = angles["time_s"]
        if "frame" in df.columns:
            angles["original_frame_index"] = df["frame"].to_numpy(dtype=int)
        rows.append(angles)
    if not rows:
        raise FileNotFoundError(
            "Cannot find P7 Mocap direct sagittal joint angle file. Please specify "
            "mocap_angle_gt_path in config_stage4.yaml or provide the previous angle computation result."
        )
    return pd.concat(rows, ignore_index=True)


def align_pred_and_gt_angles(
    pred_angles: np.ndarray,
    pred_meta: dict[str, Any],
    gt_df: pd.DataFrame,
    report_lines: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    aligned_pred: list[np.ndarray] = []
    aligned_gt: list[np.ndarray] = []
    aligned_time: list[np.ndarray] = []
    aligned_trial: list[np.ndarray] = []
    aligned_frame: list[np.ndarray] = []
    aligned_source: list[np.ndarray] = []
    for trial in sorted(set(pred_meta["trial_id"].tolist())):
        pred_mask = pred_meta["trial_id"] == trial
        gt_trial = gt_df[gt_df["trial_id"].astype(str) == str(trial)].copy()
        if gt_trial.empty:
            report_lines.append(f"WARNING: no direct GT angles found for {trial}; skipped.")
            continue
        idx = np.where(pred_mask)[0]
        pred_time = pred_meta["timestamps"][idx]
        gt_time_col = "timestamp" if "timestamp" in gt_trial.columns else "time_s"
        gt_time = gt_trial[gt_time_col].to_numpy(dtype=float)
        gt_values = gt_trial[[DIRECT_ANGLE_COLUMNS[name] for name in ANGLE_NAMES]].to_numpy(dtype=float)
        if np.isfinite(pred_time).any() and np.isfinite(gt_time).any():
            valid = np.isfinite(pred_time) & (pred_time >= np.nanmin(gt_time)) & (pred_time <= np.nanmax(gt_time))
            interp = np.column_stack([np.interp(pred_time[valid], gt_time, gt_values[:, i]) for i in range(gt_values.shape[1])])
            aligned_pred.append(pred_angles[idx][valid])
            aligned_gt.append(interp)
            aligned_time.append(pred_time[valid])
            aligned_trial.append(np.array([trial] * int(valid.sum())))
            aligned_frame.append(pred_meta["frame_index"][idx][valid])
            aligned_source.append(pred_meta.get("source_file", np.array([""] * len(pred_angles)))[idx][valid])
            report_lines.append(f"{trial}: aligned by timestamp interpolation, rows={int(valid.sum())}.")
        elif "original_frame_index" in gt_trial.columns and np.any(pred_meta["frame_index"][idx] >= 0):
            left = pd.DataFrame({"frame": pred_meta["frame_index"][idx], "pred_i": np.arange(len(idx))})
            right = gt_trial.rename(columns={"original_frame_index": "frame"})
            merged = left.merge(right, on="frame", how="inner")
            pred_sel = idx[merged["pred_i"].to_numpy(dtype=int)]
            aligned_pred.append(pred_angles[pred_sel])
            aligned_gt.append(merged[[DIRECT_ANGLE_COLUMNS[name] for name in ANGLE_NAMES]].to_numpy(dtype=float))
            aligned_time.append(np.arange(len(pred_sel), dtype=float))
            aligned_trial.append(np.array([trial] * len(pred_sel)))
            aligned_frame.append(pred_meta["frame_index"][pred_sel])
            aligned_source.append(pred_meta.get("source_file", np.array([""] * len(pred_angles)))[pred_sel])
            report_lines.append(f"{trial}: aligned by frame_index inner join, rows={len(pred_sel)}.")
        else:
            n = min(len(idx), len(gt_trial))
            aligned_pred.append(pred_angles[idx[:n]])
            aligned_gt.append(gt_values[:n])
            aligned_time.append(np.arange(n, dtype=float))
            aligned_trial.append(np.array([trial] * n))
            aligned_frame.append(pred_meta["frame_index"][idx[:n]])
            aligned_source.append(pred_meta.get("source_file", np.array([""] * len(pred_angles)))[idx[:n]])
            report_lines.append(f"WARNING: {trial}: aligned by trim-to-min-length, rows={n}.")
    if not aligned_pred:
        raise ValueError("No pred/GT angle rows were aligned.")
    return (
        np.concatenate(aligned_pred, axis=0),
        np.concatenate(aligned_gt, axis=0),
        np.concatenate(aligned_time, axis=0),
        np.concatenate(aligned_trial, axis=0),
        np.concatenate(aligned_frame, axis=0),
        np.concatenate(aligned_source, axis=0),
    )


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 3:
        return math.nan
    if np.nanstd(a[finite]) < 1e-12 or np.nanstd(b[finite]) < 1e-12:
        return math.nan
    return float(np.corrcoef(a[finite], b[finite])[0, 1])


def safe_r2(pred: np.ndarray, gt: np.ndarray) -> float:
    finite = np.isfinite(pred) & np.isfinite(gt)
    if finite.sum() == 0:
        return math.nan
    ss_res = float(np.sum((pred[finite] - gt[finite]) ** 2))
    ss_tot = float(np.sum((gt[finite] - np.mean(gt[finite])) ** 2))
    return math.nan if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot


def compute_angle_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    diff = pred - gt
    metrics = {
        "overall_angle_rmse_deg": float(np.sqrt(np.nanmean(diff**2))),
        "overall_angle_mae_deg": float(np.nanmean(np.abs(diff))),
        "overall_angle_corr": safe_corr(pred.reshape(-1), gt.reshape(-1)),
        "overall_r2_score": safe_r2(pred.reshape(-1), gt.reshape(-1)),
        "per_angle": {},
    }
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(ANGLE_NAMES):
        d = diff[:, idx]
        row = {
            "angle": name,
            "rmse_deg": float(np.sqrt(np.nanmean(d**2))),
            "mae_deg": float(np.nanmean(np.abs(d))),
            "pearson_corr": safe_corr(pred[:, idx], gt[:, idx]),
            "max_abs_error_deg": float(np.nanmax(np.abs(d))),
            "mean_error_deg": float(np.nanmean(d)),
            "std_error_deg": float(np.nanstd(d)),
        }
        metrics["per_angle"][name] = {k: v for k, v in row.items() if k != "angle"}
        rows.append(row)
    return metrics, rows


def save_angle_predictions_csv(path: Path, pred: np.ndarray, gt: np.ndarray, timestamps: np.ndarray, trial_id: np.ndarray, frame_indices: np.ndarray | None = None, source_file: np.ndarray | None = None) -> None:
    data: dict[str, Any] = {"trial_id": trial_id, "timestamp": timestamps}
    if frame_indices is not None:
        data["frame_index"] = frame_indices
    if source_file is not None:
        data["source_file"] = source_file
    for i, name in enumerate(ANGLE_NAMES):
        data[f"pred_{name}"] = pred[:, i]
        data[f"gt_{name}"] = gt[:, i]
        data[f"error_{name}"] = pred[:, i] - gt[:, i]
    pd.DataFrame(data).to_csv(path, index=False, na_rep="NaN")


def _safe_plot_name(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unknown"


def _trial_boundaries(trial_ids: np.ndarray | None) -> list[tuple[int, int, str]]:
    if trial_ids is None:
        return []
    trials = np.asarray(trial_ids).astype(str)
    if trials.size == 0:
        return []
    segments: list[tuple[int, int, str]] = []
    start = 0
    for idx in range(1, len(trials)):
        if trials[idx] != trials[idx - 1]:
            segments.append((start, idx, trials[start]))
            start = idx
    segments.append((start, len(trials), trials[start]))
    return segments


def _plot_by_trial(
    ax: Any,
    x: np.ndarray,
    y: np.ndarray,
    *,
    label: str,
    trial_segments: list[tuple[int, int, str]],
    **kwargs: Any,
) -> None:
    if not trial_segments:
        ax.plot(x, y, label=label, **kwargs)
        return
    for seg_idx, (start, end, _) in enumerate(trial_segments):
        ax.plot(x[start:end], y[start:end], label=label if seg_idx == 0 else None, **kwargs)


def _draw_trial_boundaries(ax: Any, trial_segments: list[tuple[int, int, str]]) -> None:
    if len(trial_segments) <= 1:
        return
    for start, _, _ in trial_segments[1:]:
        ax.axvline(start, color="0.80", linewidth=0.6, alpha=0.45, zorder=0)


def _pretty_angle_name(name: str) -> str:
    return name.replace("_flexion_extension", "").replace("_dorsiflexion_plantarflexion", "").replace("_", " ").title()


def plot_angle_results(
    pred: np.ndarray,
    gt: np.ndarray,
    timestamps: np.ndarray,
    rows: list[dict[str, Any]],
    output_dir: Path,
    save_individual: bool = True,
    prefix: str = "stage4",
    trial_ids: np.ndarray | None = None,
) -> None:
    if plt is None:
        print("WARNING: matplotlib is not installed; skipping Stage 4 plots.")
        return
    suffix = "" if prefix == "stage4" else f"_{prefix.removeprefix('stage4_')}"
    trial_segments = _trial_boundaries(trial_ids)
    has_multiple_trials = len(trial_segments) > 1
    # For multi-trial outputs, sample index keeps trials separated; timestamps often reset per trial.
    x = np.arange(len(pred)) if has_multiple_trials or not np.isfinite(timestamps).any() else timestamps
    xlabel = "aligned sample index" if has_multiple_trials else "time (s)"

    fig, axes = plt.subplots(3, 2, figsize=(22, 14), sharex=True)
    for i, name in enumerate(ANGLE_NAMES):
        ax = axes.flat[i]
        _plot_by_trial(ax, x, gt[:, i], label="Mocap direct", trial_segments=trial_segments, linewidth=1.7, color="#1f77b4")
        _plot_by_trial(ax, x, pred[:, i], label="Stage 3 rot6d", trial_segments=trial_segments, linewidth=1.45, alpha=0.9, color="#d62728")
        _draw_trial_boundaries(ax, trial_segments)
        ax.set_title(f"{_pretty_angle_name(name)} | RMSE {rows[i]['rmse_deg']:.2f} deg", fontsize=13)
        ax.set_ylabel("deg")
        ax.grid(True, alpha=0.22)
        if i == 0:
            ax.legend(loc="upper right", framealpha=0.9)
    for ax in axes[-1, :]:
        ax.set_xlabel(xlabel)
    fig.suptitle("Stage 4 sagittal angle comparison", fontsize=16, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_dir / f"angle_trajectory_comparison_stage4{suffix}.png", dpi=240)
    plt.close(fig)

    mean_abs = np.nanmean(np.abs(pred - gt), axis=1)
    fig, ax = plt.subplots(figsize=(18, 5.5))
    _plot_by_trial(ax, x, mean_abs, label="Mean absolute error", trial_segments=trial_segments, linewidth=1.4, color="#9467bd")
    _draw_trial_boundaries(ax, trial_segments)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean absolute angle error (deg)")
    ax.set_title("Stage 4 angle error over time")
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_dir / f"angle_error_over_time_stage4{suffix}.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5.2))
    labels = [_pretty_angle_name(row["angle"]) for row in rows]
    values = [row["rmse_deg"] for row in rows]
    bars = ax.bar(labels, values, color="#4c78a8")
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3, fontsize=9)
    ax.set_ylabel("RMSE (deg)")
    ax.set_title("Stage 4 per-angle RMSE")
    ax.tick_params(axis="x", rotation=20)
    ax.margins(y=0.15)
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / f"per_angle_rmse_bar_stage4{suffix}.png", dpi=240)
    plt.close(fig)

    if save_individual:
        detail_dir = output_dir / "angle_trajectories"
        detail_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(ANGLE_NAMES):
            fig, ax = plt.subplots(figsize=(18, 5.2))
            _plot_by_trial(ax, x, gt[:, i], label="Mocap direct", trial_segments=trial_segments, linewidth=1.7, color="#1f77b4")
            _plot_by_trial(ax, x, pred[:, i], label="Stage 3 rot6d", trial_segments=trial_segments, linewidth=1.45, alpha=0.9, color="#d62728")
            _draw_trial_boundaries(ax, trial_segments)
            ax.set_title(f"{_pretty_angle_name(name)} | RMSE {rows[i]['rmse_deg']:.2f} deg")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("deg")
            ax.grid(True, alpha=0.22)
            ax.legend(loc="upper right", framealpha=0.9)
            fig.tight_layout()
            fig.savefig(detail_dir / f"{name}.png", dpi=240)
            plt.close(fig)

        if trial_segments:
            trial_dir = output_dir / "angle_trajectories_by_trial"
            trial_dir.mkdir(parents=True, exist_ok=True)
            for start, end, trial in trial_segments:
                local_timestamps = np.asarray(timestamps[start:end], dtype=float)
                if np.isfinite(local_timestamps).any():
                    local_x = local_timestamps
                    local_xlabel = "time (s)"
                else:
                    local_x = np.arange(end - start)
                    local_xlabel = "sample index"
                fig, axes = plt.subplots(3, 2, figsize=(18, 12), sharex=True)
                for i, name in enumerate(ANGLE_NAMES):
                    ax = axes.flat[i]
                    ax.plot(local_x, gt[start:end, i], label="Mocap direct", linewidth=1.7, color="#1f77b4")
                    ax.plot(local_x, pred[start:end, i], label="Stage 3 rot6d", linewidth=1.45, alpha=0.9, color="#d62728")
                    err = pred[start:end, i] - gt[start:end, i]
                    rmse = float(np.sqrt(np.nanmean(err ** 2)))
                    ax.set_title(f"{_pretty_angle_name(name)} | RMSE {rmse:.2f} deg", fontsize=12)
                    ax.set_ylabel("deg")
                    ax.grid(True, alpha=0.22)
                    if i == 0:
                        ax.legend(loc="upper right", framealpha=0.9)
                for ax in axes[-1, :]:
                    ax.set_xlabel(local_xlabel)
                fig.suptitle(f"Stage 4 sagittal angles - {trial}", fontsize=15, y=0.995)
                fig.tight_layout(rect=(0, 0, 1, 0.98))
                fig.savefig(trial_dir / f"{_safe_plot_name(trial)}.png", dpi=240)
                plt.close(fig)


def write_angle_definition(path: Path) -> None:
    text = """Stage 4 angle definition used

Previous Mocap direct angle definition found and reused:
- Direct GT is computed with compute_sagittal_angles.py from all_lower_joint_gt pelvis-frame y/z coordinates.
- +y is anterior/forward and +z is proximal/up in the pelvis frame.
- Sagittal plane is the pelvis y/z plane.
- Hip angle: signed angle from pelvis vertical down [0, -1] in y/z to thigh vector.
- Knee angle: absolute signed angle from thigh vector to shank vector.
- Ankle angle: signed angle from shank vector to foot vector.

Rot6D angle reconstruction found and reused from compare_rot6d_sagittal_angles.py:
- Rotation targets are 6 joint-relative rotations: left/right hip, knee, ankle.
- Hip rotation is treated as thigh orientation in the pelvis frame.
- R_thigh = R_hip.
- R_shank = R_thigh @ R_knee.
- R_foot = R_shank @ R_ankle.
- Segment long axis is rotation matrix column 2.
- The same signed y/z projection formula is then applied.

No offset correction is applied.
"""
    path.write_text(text, encoding="utf-8")


def write_warnings(path: Path, warnings: list[str]) -> None:
    path.write_text("\n".join(warnings) + ("\n" if warnings else ""), encoding="utf-8")


def save_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
