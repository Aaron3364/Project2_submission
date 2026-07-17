"""Continuous trial-level Stage4 evaluation from sliding-window Stage3 outputs.

This is intended for trial-level test splits.  Each test trial is reconstructed
from its sliding windows with center-weighted overlap fusion:

    absolute_frame = cycle_id + local_frame

The center of each window receives the largest weight and window boundaries
receive small weights.  This reduces boundary jitter before plotting and
computing trial-level Stage4 angle metrics.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_s1s2_mocap_s3_frame_stage1234 import ROTATION_NAMES
from run_single_gait_cycle_stage1234 import ANGLE_NAMES, rot6d_to_angles


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unknown"


def angle_metrics_flat(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    mask = np.isfinite(pred) & np.isfinite(gt)
    pred = pred[mask]
    gt = gt[mask]
    err = pred - gt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    if len(pred) > 1 and np.std(pred) > 1e-12 and np.std(gt) > 1e-12:
        corr = float(np.corrcoef(pred, gt)[0, 1])
    else:
        corr = float("nan")
    denom = float(np.sum((gt - np.mean(gt)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / denom) if denom > 1e-12 else float("nan")
    return {"rmse_deg": rmse, "mae_deg": mae, "pcc": corr, "r2": r2, "n": int(len(pred))}


def center_weights(seq_len: int, floor: float = 0.08) -> np.ndarray:
    if seq_len <= 1:
        return np.ones((seq_len,), dtype=np.float64)
    w = np.hanning(seq_len)
    if not np.isfinite(w).all() or np.max(w) <= 1e-12:
        w = np.ones((seq_len,), dtype=np.float64)
    w = w / np.max(w)
    return np.maximum(w, floor).astype(np.float64)


def fuse_trial_windows(
    pred_angles: np.ndarray,
    gt_angles: np.ndarray,
    domains: np.ndarray,
    subject_ids: np.ndarray,
    trial_ids: np.ndarray,
    cycle_ids: np.ndarray,
    splits: np.ndarray,
    weight_floor: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seq_len = pred_angles.shape[1]
    weights = center_weights(seq_len, floor=weight_floor)
    rows = []
    reports = []

    test_indices = np.where(splits.astype(str) == "test")[0]
    groups = sorted({(str(domains[i]), str(subject_ids[i]), str(trial_ids[i])) for i in test_indices})
    for domain, subject, trial in groups:
        idx = [
            i
            for i in test_indices
            if str(domains[i]) == domain and str(subject_ids[i]) == subject and str(trial_ids[i]) == trial
        ]
        pred_sum: dict[int, np.ndarray] = {}
        gt_sum: dict[int, np.ndarray] = {}
        weight_sum: dict[int, float] = {}
        overlap_count: dict[int, int] = {}
        for sample_idx in idx:
            start = int(cycle_ids[sample_idx])
            for local_frame in range(seq_len):
                frame = start + local_frame
                w = float(weights[local_frame])
                if frame not in pred_sum:
                    pred_sum[frame] = np.zeros((pred_angles.shape[-1],), dtype=np.float64)
                    gt_sum[frame] = np.zeros((gt_angles.shape[-1],), dtype=np.float64)
                    weight_sum[frame] = 0.0
                    overlap_count[frame] = 0
                pred_sum[frame] += pred_angles[sample_idx, local_frame] * w
                gt_sum[frame] += gt_angles[sample_idx, local_frame] * w
                weight_sum[frame] += w
                overlap_count[frame] += 1

        trial_rows = []
        for frame in sorted(pred_sum):
            pred = pred_sum[frame] / weight_sum[frame]
            gt = gt_sum[frame] / weight_sum[frame]
            row: dict[str, Any] = {
                "domain": domain,
                "subject_id": subject,
                "trial_id": trial,
                "frame": int(frame),
                "overlap_count": int(overlap_count[frame]),
                "weight_sum": float(weight_sum[frame]),
            }
            for i, name in enumerate(ANGLE_NAMES):
                row[f"pred_{name}"] = float(pred[i])
                row[f"gt_{name}"] = float(gt[i])
                row[f"error_{name}"] = float(pred[i] - gt[i])
            rows.append(row)
            trial_rows.append(row)

        trial_df = pd.DataFrame(trial_rows)
        if not trial_df.empty:
            pred_mat = np.stack([trial_df[f"pred_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1)
            gt_mat = np.stack([trial_df[f"gt_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1)
            m = angle_metrics_flat(pred_mat, gt_mat)
            reports.append(
                {
                    "subject_id": subject,
                    "trial_id": trial,
                    "domain": domain,
                    "num_windows": int(len(idx)),
                    "num_frames": int(len(trial_df)),
                    **m,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(reports)


def plot_trial(frame: pd.DataFrame, output_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(18, 12), sharex=True, constrained_layout=True)
    axes = axes.reshape(-1)
    x = frame["frame"].to_numpy()
    for ax, name in zip(axes, ANGLE_NAMES):
        pred = frame[f"pred_{name}"].to_numpy(dtype=float)
        gt = frame[f"gt_{name}"].to_numpy(dtype=float)
        rmse = angle_metrics_flat(pred, gt)["rmse_deg"]
        ax.plot(x, gt, label="Mocap GT", linewidth=1.8, color="#1f77b4")
        ax.plot(x, pred, label="Stage3 weighted fusion", linewidth=1.5, color="#d62728", alpha=0.95)
        ax.set_title(f"{name.replace('_', ' ')} | RMSE {rmse:.2f} deg")
        ax.set_ylabel("deg")
        ax.grid(True, alpha=0.22)
        if ax is axes[0]:
            ax.legend(loc="best", framealpha=0.9)
    for ax in axes[-2:]:
        ax.set_xlabel("aligned mocap frame")
    fig.suptitle(title)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="real_results/virtual_imu_real_definition_2shank_stage1234_w120_trialsplit_continuous")
    parser.add_argument("--weight_floor", type=float, default=0.08)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    stage3_path = result_dir / "stage3" / "stage3_predictions.npz"
    out_dir = result_dir / "stage4" / "continuous_trial_weighted_fusion"
    plot_dir = out_dir / "angle_trajectories_by_trial"
    plot_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(stage3_path, allow_pickle=True)
    pred_rot6d = z["pred_rot6d"].astype(np.float32)
    gt_rot6d = z["gt_rot6d"].astype(np.float32)
    if {"split", "trial_id", "cycle_id"}.issubset(set(z.files)):
        splits = z["split"].astype(str)
        subject_ids = z["subject_id"].astype(str)
        trial_ids = z["trial_id"].astype(str)
        cycle_ids = z["cycle_id"].astype(int)
        domains = z["domain"].astype(str) if "domain" in z.files else np.full((len(subject_ids),), "unknown", dtype=object)
    else:
        stage4_csv = result_dir / "stage4" / "stage4_angle_predictions.csv"
        if "sample_id" not in z.files or not stage4_csv.exists():
            raise KeyError(
                "stage3_predictions.npz does not contain split/trial_id/cycle_id. "
                f"Expected fallback metadata in {stage4_csv}."
            )
        csv_meta = pd.read_csv(stage4_csv, usecols=["sample_id", "subject_id", "trial_id", "cycle_id"])
        csv_meta = csv_meta.drop_duplicates("sample_id", keep="first")
        sample_to_idx = {str(sample_id): idx for idx, sample_id in enumerate(z["sample_id"].astype(str))}
        missing = [sample_id for sample_id in csv_meta["sample_id"].astype(str) if sample_id not in sample_to_idx]
        if missing:
            raise KeyError(f"{len(missing)} Stage4 sample_id values are missing from stage3_predictions.npz; first={missing[:3]}")
        selected = np.asarray([sample_to_idx[str(sample_id)] for sample_id in csv_meta["sample_id"]], dtype=int)
        pred_rot6d = pred_rot6d[selected]
        gt_rot6d = gt_rot6d[selected]
        splits = np.full((len(selected),), "test", dtype=object)
        subject_ids = csv_meta["subject_id"].astype(str).to_numpy()
        trial_ids = csv_meta["trial_id"].astype(str).to_numpy()
        cycle_ids = csv_meta["cycle_id"].astype(int).to_numpy()
        domains = np.full((len(selected),), "unknown", dtype=object)

    pred_angles = rot6d_to_angles(pred_rot6d, ROTATION_NAMES)
    gt_angles = rot6d_to_angles(gt_rot6d, ROTATION_NAMES)

    fused, trial_report = fuse_trial_windows(
        pred_angles,
        gt_angles,
        domains,
        subject_ids,
        trial_ids,
        cycle_ids,
        splits,
        args.weight_floor,
    )
    fused.to_csv(out_dir / "stage4_continuous_weighted_angle_predictions.csv", index=False)
    trial_report.to_csv(out_dir / "per_trial_metrics.csv", index=False)

    pred_all = np.stack([fused[f"pred_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1)
    gt_all = np.stack([fused[f"gt_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1)
    per_angle = []
    for name in ANGLE_NAMES:
        per_angle.append({"angle": name, **angle_metrics_flat(fused[f"pred_{name}"], fused[f"gt_{name}"])})
    per_angle_df = pd.DataFrame(per_angle)
    per_angle_df.to_csv(out_dir / "per_angle_metrics.csv", index=False)
    macro_joint_rmse = float(per_angle_df["rmse_deg"].mean())
    pooled_legacy = angle_metrics_flat(pred_all, gt_all)

    plot_rows = []
    group_cols = ["domain", "subject_id", "trial_id"] if "domain" in fused.columns else ["subject_id", "trial_id"]
    for key, frame in fused.groupby(group_cols, sort=True):
        if len(group_cols) == 3:
            domain, subject, trial = key
        else:
            subject, trial = key
            domain = "unknown"
        frame = frame.sort_values("frame")
        path = plot_dir / f"{safe_name(str(domain))}_{safe_name(str(subject))}_{safe_name(str(trial))}.png"
        plot_trial(frame, path, f"{domain} {subject} {trial} Stage4 continuous weighted fusion")
        plot_rows.append({"domain": domain, "subject_id": subject, "trial_id": trial, "plot_path": str(path), "num_frames": int(len(frame))})
    pd.DataFrame(plot_rows).to_csv(out_dir / "plot_index.csv", index=False)

    payload = {
        "method": "continuous trial-level reconstruction from test sliding windows with center-weighted overlap fusion",
        "source_stage3_predictions": str(stage3_path),
        "weighting": {
            "window": "Hann",
            "floor": float(args.weight_floor),
            "absolute_frame": "cycle_id + local_frame",
        },
        "num_test_trials": int(len(plot_rows)),
        "num_fused_frames": int(len(fused)),
        "primary_metric": "arithmetic mean of the six sagittal joint-angle RMSE values",
        "macro_joint_rmse_deg": macro_joint_rmse,
        "pooled_legacy_metrics": pooled_legacy,
        "angle_names": list(ANGLE_NAMES),
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    readme = f"""# Continuous Trial Weighted Fusion Stage4

This directory was generated by `evaluate_stage4_continuous_trial_fusion.py`.

Method:
- Use only windows with `split == test`.
- Reconstruct each test trial with `absolute_frame = cycle_id + local_frame`.
- Fuse overlapping predictions with center-weighted Hann window weights.
- Window boundary weights are floored at `{args.weight_floor}` to preserve edge coverage.

Primary metric:
- Macro joint RMSE: {macro_joint_rmse:.4f} deg
- Definition: arithmetic mean of the six sagittal joint-angle RMSE values.

Legacy pooled metric (all angles and frames flattened):
- RMSE: {pooled_legacy['rmse_deg']:.4f} deg
- MAE: {pooled_legacy['mae_deg']:.4f} deg
- PCC: {pooled_legacy['pcc']:.4f}
- R2: {pooled_legacy['r2']:.4f}

Outputs:
- `stage4_continuous_weighted_angle_predictions.csv`
- `per_angle_metrics.csv`
- `per_trial_metrics.csv`
- `angle_trajectories_by_trial/`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    print(f"Output: {out_dir}")
    print(f"Trials: {len(plot_rows)}")
    print(f"Macro joint RMSE={macro_joint_rmse:.4f} deg")


if __name__ == "__main__":
    main()
