"""Utilities for Stage 4 xz-plane lower-limb angle evaluation.

This module intentionally does not modify the existing yz sagittal Stage 4
pipeline.  It reuses the same joint-relative rotation accumulation convention
and evaluates frontal-plane projected angles in the pelvis x/z plane.
"""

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
except ImportError:  # pragma: no cover - handled at runtime
    plt = None

import numpy as np
import pandas as pd

from rotation_utils import rot6d_to_matrix


XZ_ANGLE_NAMES = (
    "left_hip_xz_abduction_adduction",
    "right_hip_xz_abduction_adduction",
    "left_knee_xz_varus_valgus",
    "right_knee_xz_varus_valgus",
    "left_ankle_xz_inversion_eversion",
    "right_ankle_xz_inversion_eversion",
)

JOINTS = (
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
)


def infer_trial_name(path: str | Path) -> str:
    match = re.search(r"hemi\d+", str(path), flags=re.IGNORECASE)
    return match.group(0) if match else Path(path).stem


def infer_subject_from_trial(trial: str) -> str:
    match = re.match(r"hemi(\d{2})", str(trial), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot infer subject id from trial {trial!r}")
    return f"P{int(match.group(1))}"


def infer_condition_from_trial(trial: str) -> str:
    text = str(trial)
    code = text[6:8]
    if code == "01":
        return "with_cane"
    if code == "02":
        return "without_cane"
    raise ValueError(f"Cannot infer condition from trial {trial!r}")


def find_all_lower_joint_gt_path(
    trial: str,
    roots: list[str | Path],
    project_root: str | Path = ".",
) -> Path:
    subject = infer_subject_from_trial(trial)
    condition = infer_condition_from_trial(trial)
    filename = f"{trial}_all_lower_joint_gt.csv"
    project_root = Path(project_root)
    candidates: list[Path] = []
    for root in roots:
        root_path = Path(root)
        if not root_path.is_absolute():
            root_path = project_root / root_path
        candidates.extend(
            [
                root_path / subject / condition / filename,
                root_path / condition / filename,
                root_path / filename,
            ]
        )
    for path in candidates:
        if path.exists():
            return path
    found = list(project_root.rglob(filename))
    if found:
        return found[0]
    raise FileNotFoundError(f"Cannot find all_lower_joint_gt CSV for {trial}")


def _resolve_joint_axis_column(df: pd.DataFrame, joint: str, axis: str) -> str:
    candidates = (
        f"all_lower_joint_gt_{joint}_pelvis_{axis}_mm",
        f"{joint}_pelvis_{axis}_mm",
        f"{joint}_{axis}_mm",
        f"{joint}_{axis}",
    )
    lower = {str(col).lower(): str(col) for col in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    preview = ", ".join(map(str, df.columns[:40]))
    raise ValueError(f"Missing {joint} {axis} column. Available columns include: {preview}")


def _joint_xyz(df: pd.DataFrame, joint: str) -> np.ndarray:
    cols = [_resolve_joint_axis_column(df, joint, axis) for axis in ("x", "y", "z")]
    return df[cols].to_numpy(dtype=float)


def signed_angle_xz_deg(from_xyz: np.ndarray, to_xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Signed angle from ``from_xyz`` to ``to_xyz`` after x/z projection.

    The projected 2D coordinate is [x, z], so the cross product is
    a_x * b_z - a_z * b_x.  Rows with missing values or near-zero projected
    vectors are returned as NaN.
    """

    from_xz = np.asarray(from_xyz, dtype=float)[..., [0, 2]]
    to_xz = np.asarray(to_xyz, dtype=float)[..., [0, 2]]
    if from_xz.ndim == 1:
        from_xz = np.broadcast_to(from_xz, to_xz.shape)
    if to_xz.ndim == 1:
        to_xz = np.broadcast_to(to_xz, from_xz.shape)

    angle = np.full(from_xz.shape[0], np.nan, dtype=float)
    finite = np.isfinite(from_xz).all(axis=1) & np.isfinite(to_xz).all(axis=1)
    from_norm = np.linalg.norm(from_xz, axis=1)
    to_norm = np.linalg.norm(to_xz, axis=1)
    valid = finite & (from_norm > eps) & (to_norm > eps)
    if not np.any(valid):
        return angle
    dot = np.sum(from_xz[valid] * to_xz[valid], axis=1) / (from_norm[valid] * to_norm[valid])
    cross = (
        from_xz[valid, 0] * to_xz[valid, 1]
        - from_xz[valid, 1] * to_xz[valid, 0]
    ) / (from_norm[valid] * to_norm[valid])
    angle[valid] = np.degrees(np.arctan2(cross, np.clip(dot, -1.0, 1.0)))
    return angle


def maybe_normalize_left_right_sign(angles: np.ndarray, normalize: bool) -> np.ndarray:
    if not normalize:
        return angles
    out = np.array(angles, copy=True)
    out[:, [0, 2, 4]] *= -1.0
    return out


def compute_mocap_xz_angles_from_all_lower_joint_gt(
    csv_or_df: str | Path | pd.DataFrame,
    *,
    trial_id: str | None = None,
    normalize_left_right_sign: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(csv_or_df) if not isinstance(csv_or_df, pd.DataFrame) else csv_or_df.copy()
    points = {joint: _joint_xyz(df, joint) for joint in JOINTS}
    out = pd.DataFrame()
    if "time" in df.columns:
        out["timestamp"] = pd.to_numeric(df["time"], errors="coerce")
    elif "timestamp" in df.columns:
        out["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    else:
        out["timestamp"] = np.arange(len(df), dtype=float)
    if "frame" in df.columns:
        out["frame_index"] = pd.to_numeric(df["frame"], errors="coerce").astype("Int64")
    elif "frame_index" in df.columns:
        out["frame_index"] = pd.to_numeric(df["frame_index"], errors="coerce").astype("Int64")
    else:
        out["frame_index"] = np.arange(len(df), dtype=int)
    if trial_id is not None:
        out["trial_id"] = str(trial_id)

    pelvis_down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), (len(df), 3))
    angles = np.full((len(df), len(XZ_ANGLE_NAMES)), np.nan, dtype=float)
    for side, col_offset in (("left", 0), ("right", 1)):
        thigh = points[f"{side}_knee"] - points[f"{side}_hip"]
        shank = points[f"{side}_ankle"] - points[f"{side}_knee"]
        foot = points[f"{side}_foot"] - points[f"{side}_ankle"]
        angles[:, col_offset] = signed_angle_xz_deg(pelvis_down, thigh)
        angles[:, 2 + col_offset] = signed_angle_xz_deg(thigh, shank)
        angles[:, 4 + col_offset] = signed_angle_xz_deg(shank, foot)
    angles = maybe_normalize_left_right_sign(angles, normalize_left_right_sign)
    for idx, name in enumerate(XZ_ANGLE_NAMES):
        out[f"{name}_gt"] = angles[:, idx]
    return out


def rotation_matrices_from_stage3_npz(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    if "pred_rotation_matrix" in data.files:
        rot = np.asarray(data["pred_rotation_matrix"], dtype=np.float32)
    elif "pred_rot6d" in data.files:
        import torch

        rot = rot6d_to_matrix(torch.as_tensor(data["pred_rot6d"], dtype=torch.float32).reshape(-1, 6)).numpy()
        rot = rot.reshape(-1, 6, 3, 3).astype(np.float32)
    else:
        raise ValueError(f"{path} must contain pred_rotation_matrix or pred_rot6d")
    meta = {key: data[key] for key in data.files if key != "pred_rotation_matrix"}
    return rot, meta


def compute_prediction_xz_angles_from_rotation_matrix(
    rotation_matrices: np.ndarray,
    rotation_joint_names: list[str],
    *,
    normalize_left_right_sign: bool = False,
) -> np.ndarray:
    name_to_idx = {name: idx for idx, name in enumerate(map(str, rotation_joint_names))}
    missing = [name for name in ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle") if name not in name_to_idx]
    if missing:
        raise ValueError(f"Missing rotation targets for xz evaluation: {missing}")

    out = np.full((rotation_matrices.shape[0], len(XZ_ANGLE_NAMES)), np.nan, dtype=float)
    pelvis_down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), (rotation_matrices.shape[0], 3))
    for side, col_offset in (("left", 0), ("right", 1)):
        R_thigh = rotation_matrices[:, name_to_idx[f"{side}_hip"]]
        R_knee = rotation_matrices[:, name_to_idx[f"{side}_knee"]]
        R_ankle = rotation_matrices[:, name_to_idx[f"{side}_ankle"]]
        R_shank = R_thigh @ R_knee
        R_foot = R_shank @ R_ankle
        thigh = R_thigh[:, :, 2]
        shank = R_shank[:, :, 2]
        foot = R_foot[:, :, 2]
        out[:, col_offset] = signed_angle_xz_deg(pelvis_down, thigh)
        out[:, 2 + col_offset] = signed_angle_xz_deg(thigh, shank)
        out[:, 4 + col_offset] = signed_angle_xz_deg(shank, foot)
    return maybe_normalize_left_right_sign(out, normalize_left_right_sign)


def align_xz_predictions_with_mocap(
    pred_angles: np.ndarray,
    pred_meta: dict[str, np.ndarray],
    gt_roots: list[str | Path],
    *,
    project_root: str | Path = ".",
    normalize_left_right_sign: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    trial_ids = np.asarray(pred_meta.get("trial_id", []), dtype=str)
    timestamps = np.asarray(pred_meta.get("timestamps", np.arange(len(pred_angles), dtype=float)))
    frame_indices = np.asarray(
        pred_meta.get("frame_indices", pred_meta.get("frame_index", np.arange(len(pred_angles), dtype=int)))
    )
    if trial_ids.size != len(pred_angles):
        source = np.asarray(pred_meta.get("source_file", []), dtype=str)
        trial_ids = np.array([infer_trial_name(value) for value in source], dtype=str)
    if trial_ids.size != len(pred_angles):
        raise ValueError("Stage3 prediction metadata must contain trial_id or source_file for xz alignment.")

    aligned_pred: list[np.ndarray] = []
    aligned_gt: list[np.ndarray] = []
    aligned_time: list[np.ndarray] = []
    aligned_frame: list[np.ndarray] = []
    aligned_trial: list[np.ndarray] = []
    report_lines: list[str] = []
    warnings: list[str] = []

    unique_trials: list[str] = []
    for trial in trial_ids:
        if not unique_trials or unique_trials[-1] != trial:
            unique_trials.append(str(trial))

    for trial in unique_trials:
        pred_idx = np.where(trial_ids == trial)[0]
        if pred_idx.size == 0:
            continue
        try:
            gt_path = find_all_lower_joint_gt_path(trial, gt_roots, project_root)
            gt_df = compute_mocap_xz_angles_from_all_lower_joint_gt(
                gt_path,
                trial_id=trial,
                normalize_left_right_sign=normalize_left_right_sign,
            )
        except Exception as exc:  # keep evaluation going and report skipped trials
            warnings.append(f"WARNING: no xz Mocap GT angles found for {trial}; skipped. Reason: {exc}")
            continue

        pred_t = pd.to_numeric(pd.Series(timestamps[pred_idx]), errors="coerce").to_numpy(dtype=float)
        pred_f = pd.to_numeric(pd.Series(frame_indices[pred_idx]), errors="coerce").to_numpy(dtype=float)
        gt_values = gt_df[[f"{name}_gt" for name in XZ_ANGLE_NAMES]].to_numpy(dtype=float)
        gt_time = gt_df["timestamp"].to_numpy(dtype=float) if "timestamp" in gt_df else np.full(len(gt_df), np.nan)
        gt_frame = gt_df["frame_index"].to_numpy(dtype=float) if "frame_index" in gt_df else np.full(len(gt_df), np.nan)

        use_merge = np.isfinite(pred_t).all() and np.isfinite(gt_time).all() and np.intersect1d(pred_t, gt_time).size > 1
        if use_merge:
            pred_df = pd.DataFrame({"timestamp": pred_t, "_pred_row": np.arange(pred_idx.size)})
            gt_tmp = gt_df[["timestamp", *[f"{name}_gt" for name in XZ_ANGLE_NAMES]]].copy()
            merged = pred_df.merge(gt_tmp, on="timestamp", how="inner")
            rows = merged["_pred_row"].to_numpy(dtype=int)
            aligned_pred.append(pred_angles[pred_idx[rows]])
            aligned_gt.append(merged[[f"{name}_gt" for name in XZ_ANGLE_NAMES]].to_numpy(dtype=float))
            aligned_time.append(merged["timestamp"].to_numpy(dtype=float))
            aligned_frame.append(pred_f[rows])
            aligned_trial.append(np.full(len(rows), trial, dtype=object))
            report_lines.append(f"{trial}: aligned by exact timestamp merge, rows={len(rows)}.")
            continue

        if np.isfinite(pred_t).all() and np.isfinite(gt_time).all() and len(gt_time) > 1:
            order = np.argsort(gt_time)
            interp_gt = np.column_stack(
                [np.interp(pred_t, gt_time[order], gt_values[order, col]) for col in range(gt_values.shape[1])]
            )
            aligned_pred.append(pred_angles[pred_idx])
            aligned_gt.append(interp_gt)
            aligned_time.append(pred_t)
            aligned_frame.append(pred_f)
            aligned_trial.append(np.full(pred_idx.size, trial, dtype=object))
            report_lines.append(f"{trial}: aligned by timestamp interpolation, rows={pred_idx.size}.")
            continue

        if np.isfinite(pred_f).all() and np.isfinite(gt_frame).all() and np.intersect1d(pred_f, gt_frame).size > 1:
            pred_df = pd.DataFrame({"frame_index": pred_f, "_pred_row": np.arange(pred_idx.size)})
            gt_tmp = pd.DataFrame({"frame_index": gt_frame}).join(pd.DataFrame(gt_values, columns=[f"{name}_gt" for name in XZ_ANGLE_NAMES]))
            merged = pred_df.merge(gt_tmp, on="frame_index", how="inner")
            rows = merged["_pred_row"].to_numpy(dtype=int)
            aligned_pred.append(pred_angles[pred_idx[rows]])
            aligned_gt.append(merged[[f"{name}_gt" for name in XZ_ANGLE_NAMES]].to_numpy(dtype=float))
            aligned_time.append(pred_t[rows])
            aligned_frame.append(merged["frame_index"].to_numpy(dtype=float))
            aligned_trial.append(np.full(len(rows), trial, dtype=object))
            report_lines.append(f"{trial}: aligned by frame_index merge, rows={len(rows)}.")
            continue

        n = min(pred_idx.size, len(gt_values))
        warnings.append(f"WARNING: {trial}: aligned by trim-to-min-length, rows={n}.")
        aligned_pred.append(pred_angles[pred_idx[:n]])
        aligned_gt.append(gt_values[:n])
        aligned_time.append(pred_t[:n] if pred_t.size else np.arange(n, dtype=float))
        aligned_frame.append(pred_f[:n] if pred_f.size else np.arange(n, dtype=float))
        aligned_trial.append(np.full(n, trial, dtype=object))

    if not aligned_pred:
        raise ValueError("No xz pred/GT angle rows were aligned.")
    return (
        np.vstack(aligned_pred),
        np.vstack(aligned_gt),
        np.concatenate(aligned_time),
        np.concatenate(aligned_frame),
        np.concatenate(aligned_trial),
        report_lines,
        warnings,
    )


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2 or np.nanstd(a[mask]) < 1e-12 or np.nanstd(b[mask]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def _r2_score(pred: np.ndarray, gt: np.ndarray) -> float:
    mask = np.isfinite(pred) & np.isfinite(gt)
    if mask.sum() < 2:
        return float("nan")
    ss_res = float(np.sum((pred[mask] - gt[mask]) ** 2))
    ss_tot = float(np.sum((gt[mask] - np.mean(gt[mask])) ** 2))
    return float("nan") if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot


def compute_xz_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    diff = pred - gt
    metrics = {
        "overall_xz_angle_rmse_deg": float(np.sqrt(np.nanmean(diff**2))),
        "overall_xz_angle_mae_deg": float(np.nanmean(np.abs(diff))),
        "overall_xz_angle_corr": _safe_corr(pred.reshape(-1), gt.reshape(-1)),
        "overall_xz_r2_score": _r2_score(pred.reshape(-1), gt.reshape(-1)),
        "num_samples": int(pred.shape[0]),
        "angle_names": list(XZ_ANGLE_NAMES),
    }
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(XZ_ANGLE_NAMES):
        d = diff[:, idx]
        row = {
            "angle": name,
            "rmse_deg": float(np.sqrt(np.nanmean(d**2))),
            "mae_deg": float(np.nanmean(np.abs(d))),
            "pearson_corr": _safe_corr(pred[:, idx], gt[:, idx]),
            "max_abs_error_deg": float(np.nanmax(np.abs(d))),
            "mean_error_deg": float(np.nanmean(d)),
            "std_error_deg": float(np.nanstd(d)),
        }
        rows.append(row)
    return metrics, rows


def save_xz_predictions_csv(
    path: Path,
    pred: np.ndarray,
    gt: np.ndarray,
    timestamps: np.ndarray,
    frame_indices: np.ndarray,
    trial_ids: np.ndarray,
) -> None:
    data: dict[str, Any] = {
        "timestamp": timestamps,
        "frame_index": frame_indices,
        "trial_id": trial_ids,
    }
    for idx, name in enumerate(XZ_ANGLE_NAMES):
        data[f"{name}_gt"] = gt[:, idx]
        data[f"{name}_pred"] = pred[:, idx]
        data[f"{name}_error"] = pred[:, idx] - gt[:, idx]
    pd.DataFrame(data).to_csv(path, index=False, na_rep="NaN")


def plot_xz_angle_results(
    pred: np.ndarray,
    gt: np.ndarray,
    timestamps: np.ndarray,
    trial_ids: np.ndarray,
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    if plt is None:
        print("WARNING: matplotlib is not installed; skipping xz Stage 4 plots.")
        return

    x = np.arange(len(pred)) if len(set(map(str, trial_ids))) > 1 else timestamps
    xlabel = "aligned sample index" if len(set(map(str, trial_ids))) > 1 else "time (s)"
    segments: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, len(trial_ids)):
        if str(trial_ids[idx]) != str(trial_ids[idx - 1]):
            segments.append((start, idx))
            start = idx
    segments.append((start, len(trial_ids)))

    def plot_segmented(ax: Any, values: np.ndarray, **kwargs: Any) -> None:
        for seg_idx, (a, b) in enumerate(segments):
            label = kwargs.pop("label", None) if seg_idx == 0 else None
            ax.plot(x[a:b], values[a:b], label=label, **kwargs)

    fig, axes = plt.subplots(3, 2, figsize=(22, 14), sharex=True)
    for idx, name in enumerate(XZ_ANGLE_NAMES):
        ax = axes.flat[idx]
        for seg_idx, (a, b) in enumerate(segments):
            ax.plot(x[a:b], gt[a:b, idx], label="Mocap xz GT" if seg_idx == 0 else None, linewidth=1.7)
            ax.plot(x[a:b], pred[a:b, idx], label="Stage 3 xz pred" if seg_idx == 0 else None, linewidth=1.4, linestyle="--", alpha=0.9)
        for a, _ in segments[1:]:
            ax.axvline(a, color="0.80", linewidth=0.6, alpha=0.45, zorder=0)
        ax.set_title(f"{name} | RMSE {rows[idx]['rmse_deg']:.2f} deg", fontsize=12)
        ax.set_ylabel("angle (deg)")
        ax.grid(True, alpha=0.22)
        if idx == 0:
            ax.legend(loc="upper right", framealpha=0.9)
    for ax in axes[-1, :]:
        ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(output_dir / "xz_angle_trajectory_comparison_stage4.png", dpi=240)
    plt.close(fig)

    mean_abs = np.nanmean(np.abs(pred - gt), axis=1)
    fig, ax = plt.subplots(figsize=(18, 5.5))
    for seg_idx, (a, b) in enumerate(segments):
        ax.plot(x[a:b], mean_abs[a:b], label="mean abs xz error" if seg_idx == 0 else None, linewidth=1.4)
    for a, _ in segments[1:]:
        ax.axvline(a, color="0.80", linewidth=0.6, alpha=0.45, zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean absolute angle error (deg)")
    ax.set_title("Stage 4 xz angle error over time")
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_dir / "xz_angle_error_over_time_stage4.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5.2))
    labels = [row["angle"].replace("_xz_", "\nxz\n") for row in rows]
    values = [row["rmse_deg"] for row in rows]
    bars = ax.bar(labels, values)
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3, fontsize=9)
    ax.set_ylabel("RMSE (deg)")
    ax.set_title("Stage 4 xz per-angle RMSE")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "per_angle_xz_rmse_bar_stage4.png", dpi=240)
    plt.close(fig)


def write_xz_definition(path: Path, config: dict[str, Any]) -> None:
    text = {
        "plane": "xz",
        "coordinate_system": {
            "+x": "subject right",
            "+y": "subject forward",
            "+z": "up",
        },
        "hip_reference_xz": "[0, -1] = pelvis vertical down in [x, z]",
        "knee": "signed angle from thigh_vector_xz to shank_vector_xz",
        "ankle": "signed angle from shank_vector_xz to foot_vector_xz",
        "normalize_left_right_sign": bool(config.get("normalize_left_right_sign", False)),
    }
    path.write_text(json.dumps(text, indent=2), encoding="utf-8")

