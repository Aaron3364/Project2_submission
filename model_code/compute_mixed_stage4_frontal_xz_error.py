"""Compute frontal-plane (xz) Stage4 errors for mixed real+virtual results.

Prediction:
    Stage3 predicted rotation matrices -> xz projected joint angles.

Ground truth:
    The aligned Stage2 all_lower_joint_gt labels saved in stage2_predictions.npz
    -> xz projected Mocap-direct joint angles.

Only the real-IMU test windows are evaluated, identified by the existing
stage4/stage4_angle_predictions.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from angle_utils_stage4_xz import (
    XZ_ANGLE_NAMES,
    compute_prediction_xz_angles_from_rotation_matrix,
    signed_angle_xz_deg,
)


JOINT_ORDER = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot"]


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    mask = np.isfinite(pred) & np.isfinite(gt)
    pred = pred[mask]
    gt = gt[mask]
    if len(pred) == 0:
        return {"rmse_deg": np.nan, "mae_deg": np.nan, "pcc": np.nan, "r2": np.nan, "n": 0}
    err = pred - gt
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    pcc = float(np.corrcoef(pred, gt)[0, 1]) if len(pred) > 1 and np.std(pred) > 1e-12 and np.std(gt) > 1e-12 else np.nan
    denom = float(np.sum((gt - np.mean(gt)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / denom) if denom > 1e-12 else np.nan
    return {"rmse_deg": rmse, "mae_deg": mae, "pcc": pcc, "r2": r2, "n": int(len(pred))}


def compute_gt_xz_from_lower_joints(lower: np.ndarray) -> np.ndarray:
    """Compute xz frontal projected angles from [N,T,8,3] lower-joint labels."""
    lower = np.asarray(lower, dtype=np.float64)
    n, t, _, _ = lower.shape
    flat = lower.reshape(n * t, 8, 3)
    idx = {name: i for i, name in enumerate(JOINT_ORDER)}
    pelvis_down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), (len(flat), 3))
    out = np.full((len(flat), len(XZ_ANGLE_NAMES)), np.nan, dtype=np.float64)
    for side, col_offset in (("left", 0), ("right", 1)):
        hip = flat[:, idx[f"{side}_hip"]]
        knee = flat[:, idx[f"{side}_knee"]]
        ankle = flat[:, idx[f"{side}_ankle"]]
        foot = flat[:, idx[f"{side}_foot"]]
        thigh = knee - hip
        shank = ankle - knee
        foot_vec = foot - ankle
        out[:, col_offset] = signed_angle_xz_deg(pelvis_down, thigh)
        out[:, 2 + col_offset] = signed_angle_xz_deg(thigh, shank)
        out[:, 4 + col_offset] = signed_angle_xz_deg(shank, foot_vec)
    return out.reshape(n, t, len(XZ_ANGLE_NAMES))


def center_weights(seq_len: int, floor: float) -> np.ndarray:
    w = np.hanning(seq_len)
    if np.max(w) <= 1e-12:
        w = np.ones((seq_len,), dtype=np.float64)
    w = w / np.max(w)
    return np.maximum(w, floor)


def save_window_csv(
    path: Path,
    pred: np.ndarray,
    gt: np.ndarray,
    sample_ids: np.ndarray,
    subjects: np.ndarray,
    trials: np.ndarray,
    cycle_ids: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for i in range(pred.shape[0]):
        for frame in range(pred.shape[1]):
            row = {
                "sample_id": str(sample_ids[i]),
                "subject_id": str(subjects[i]),
                "trial_id": str(trials[i]),
                "cycle_id": int(cycle_ids[i]),
                "cycle_frame": int(frame),
            }
            for j, name in enumerate(XZ_ANGLE_NAMES):
                row[f"pred_{name}"] = float(pred[i, frame, j])
                row[f"gt_{name}"] = float(gt[i, frame, j])
                row[f"error_{name}"] = float(pred[i, frame, j] - gt[i, frame, j])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def weighted_fusion(window_df: pd.DataFrame, weight_floor: float) -> pd.DataFrame:
    seq_len = int(window_df["cycle_frame"].max()) + 1
    weights = center_weights(seq_len, weight_floor)
    rows = []
    for (subject, trial), group in window_df.groupby(["subject_id", "trial_id"], sort=True):
        buckets: dict[int, dict[str, Any]] = {}
        for row in group.itertuples(index=False):
            cycle_frame = int(row.cycle_frame)
            absolute_frame = int(row.cycle_id) + cycle_frame
            weight = float(weights[min(cycle_frame, len(weights) - 1)])
            if absolute_frame not in buckets:
                buckets[absolute_frame] = {
                    "pred": np.zeros((len(XZ_ANGLE_NAMES),), dtype=np.float64),
                    "gt": np.zeros((len(XZ_ANGLE_NAMES),), dtype=np.float64),
                    "weight_sum": 0.0,
                    "overlap_count": 0,
                }
            pred = np.asarray([getattr(row, f"pred_{name}") for name in XZ_ANGLE_NAMES], dtype=np.float64)
            gt = np.asarray([getattr(row, f"gt_{name}") for name in XZ_ANGLE_NAMES], dtype=np.float64)
            buckets[absolute_frame]["pred"] += pred * weight
            buckets[absolute_frame]["gt"] += gt * weight
            buckets[absolute_frame]["weight_sum"] += weight
            buckets[absolute_frame]["overlap_count"] += 1
        for absolute_frame in sorted(buckets):
            bucket = buckets[absolute_frame]
            pred = bucket["pred"] / bucket["weight_sum"]
            gt = bucket["gt"] / bucket["weight_sum"]
            out: dict[str, Any] = {
                "subject_id": subject,
                "trial_id": trial,
                "frame": int(absolute_frame),
                "overlap_count": int(bucket["overlap_count"]),
                "weight_sum": float(bucket["weight_sum"]),
            }
            for j, name in enumerate(XZ_ANGLE_NAMES):
                out[f"pred_{name}"] = float(pred[j])
                out[f"gt_{name}"] = float(gt[j])
                out[f"error_{name}"] = float(pred[j] - gt[j])
            rows.append(out)
    return pd.DataFrame(rows)


def table_metrics(df: pd.DataFrame, prefix: str = "") -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    pred_all = np.stack([df[f"pred_{name}"].to_numpy(dtype=float) for name in XZ_ANGLE_NAMES], axis=-1)
    gt_all = np.stack([df[f"gt_{name}"].to_numpy(dtype=float) for name in XZ_ANGLE_NAMES], axis=-1)
    overall = metrics(pred_all, gt_all)
    per_angle_rows = []
    for name in XZ_ANGLE_NAMES:
        per_angle_rows.append({"angle": name, **metrics(df[f"pred_{name}"], df[f"gt_{name}"])})
    per_trial_rows = []
    for (subject, trial), group in df.groupby(["subject_id", "trial_id"], sort=True):
        pred = np.stack([group[f"pred_{name}"].to_numpy(dtype=float) for name in XZ_ANGLE_NAMES], axis=-1)
        gt = np.stack([group[f"gt_{name}"].to_numpy(dtype=float) for name in XZ_ANGLE_NAMES], axis=-1)
        per_trial_rows.append({"subject_id": subject, "trial_id": trial, "num_rows": int(len(group)), **metrics(pred, gt)})
    return overall, pd.DataFrame(per_angle_rows), pd.DataFrame(per_trial_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="real_results/mixed_real_plus_virtual_realdef_2shank_domain_aware_w120")
    parser.add_argument("--weight_floor", type=float, default=0.08)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    out_dir = result_dir / "stage4_frontal_xz"
    out_dir.mkdir(parents=True, exist_ok=True)

    stage3 = np.load(result_dir / "stage3" / "stage3_predictions.npz", allow_pickle=True)
    stage2 = np.load(result_dir / "stage2" / "stage2_predictions.npz", allow_pickle=True)
    stage4_yz = pd.read_csv(result_dir / "stage4" / "stage4_angle_predictions.csv")
    test_meta = (
        stage4_yz[["sample_id", "subject_id", "trial_id", "cycle_id"]]
        .drop_duplicates()
        .sort_values(["subject_id", "trial_id", "cycle_id", "sample_id"])
        .reset_index(drop=True)
    )

    sample_to_index = {str(sid): i for i, sid in enumerate(stage3["sample_id"].astype(str))}
    indices = np.asarray([sample_to_index[str(sid)] for sid in test_meta["sample_id"]], dtype=int)
    if not np.array_equal(stage2["sample_id"].astype(str)[indices], stage3["sample_id"].astype(str)[indices]):
        raise RuntimeError("Stage2 and Stage3 sample_id order mismatch.")

    pred_rot = stage3["pred_rotation_matrix"][indices].astype(np.float32)
    gt_lower = stage2["gt_lower_joints"][indices].astype(np.float32)
    rot_names = [str(v) for v in stage3["rotation_joint_names"]]
    pred_xz = compute_prediction_xz_angles_from_rotation_matrix(pred_rot.reshape(-1, 6, 3, 3), rot_names).reshape(len(indices), pred_rot.shape[1], len(XZ_ANGLE_NAMES))
    gt_xz = compute_gt_xz_from_lower_joints(gt_lower)

    window_df = save_window_csv(
        out_dir / "stage4_frontal_xz_angle_predictions_windows.csv",
        pred_xz,
        gt_xz,
        test_meta["sample_id"].to_numpy(),
        test_meta["subject_id"].to_numpy(),
        test_meta["trial_id"].to_numpy(),
        test_meta["cycle_id"].to_numpy(),
    )
    overall, per_angle, per_trial = table_metrics(window_df)
    per_angle.to_csv(out_dir / "per_angle_metrics_frontal_xz_windows.csv", index=False)
    per_trial.to_csv(out_dir / "per_trial_metrics_frontal_xz_windows.csv", index=False)

    fused = weighted_fusion(window_df, args.weight_floor)
    fused.to_csv(out_dir / "stage4_frontal_xz_angle_predictions_weighted_by_trial.csv", index=False)
    fused_overall, fused_per_angle, fused_per_trial = table_metrics(fused)
    fused_per_angle.to_csv(out_dir / "per_angle_metrics_frontal_xz_weighted.csv", index=False)
    fused_per_trial.to_csv(out_dir / "per_trial_metrics_frontal_xz_weighted.csv", index=False)

    payload = {
        "plane": "xz",
        "interpretation": "frontal-plane projected angles",
        "angle_names": list(XZ_ANGLE_NAMES),
        "result_dir": str(result_dir),
        "num_test_windows": int(len(indices)),
        "num_window_rows": int(len(window_df)),
        "num_fused_rows": int(len(fused)),
        "num_trials": int(fused[["subject_id", "trial_id"]].drop_duplicates().shape[0]),
        "window_metrics": overall,
        "weighted_fusion_metrics": fused_overall,
        "weight_floor": float(args.weight_floor),
    }
    (out_dir / "test_metrics_frontal_xz.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "Stage4 frontal-plane xz projected angle error",
        "",
        "Definition:",
        "- Frontal plane = xz plane, projection [x, z].",
        "- Hip: abduction/adduction projected angle.",
        "- Knee: varus/valgus projected angle.",
        "- Ankle: inversion/eversion projected angle.",
        "",
        "Window-level metrics:",
        f"- RMSE: {overall['rmse_deg']:.4f} deg",
        f"- MAE: {overall['mae_deg']:.4f} deg",
        f"- PCC: {overall['pcc']:.4f}",
        f"- R2: {overall['r2']:.4f}",
        "",
        "Weighted trial-fusion metrics:",
        f"- RMSE: {fused_overall['rmse_deg']:.4f} deg",
        f"- MAE: {fused_overall['mae_deg']:.4f} deg",
        f"- PCC: {fused_overall['pcc']:.4f}",
        f"- R2: {fused_overall['r2']:.4f}",
        "",
        "Weighted per-angle metrics:",
        fused_per_angle.to_string(index=False),
        "",
    ]
    (out_dir / "frontal_xz_error_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
