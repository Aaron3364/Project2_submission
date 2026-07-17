"""Evaluate XY-plane hip angles from predicted and ground-truth Stage 3 rotations.

This evaluator is intentionally separate from the historical XY Stage 4 script.
Both the prediction and reference angle are derived from the corresponding
Stage 3 rotation output, rather than computing the reference from direct joint
positions.  It reconstructs continuous test trials with center-weighted Hann
fusion and reports left/right hips by healthy versus paretic side.

The XY hip angle is a transverse-plane projected angle:
    signed_angle([0, 1, 0], thigh_long_axis)
after projecting both vectors onto the pelvis x/y plane.  It is not a full
three-dimensional clinical hip internal/external-rotation angle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARETIC_INFO = SCRIPT_ROOT / "data" / "Paretic_Info.csv"
ANGLE_NAMES = ("left_hip_xy_transverse_angle", "right_hip_xy_transverse_angle")


def signed_angle_xy_deg(from_xyz: np.ndarray, to_xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return the signed angle from ``from_xyz`` to ``to_xyz`` in the x/y plane."""
    from_xy = np.asarray(from_xyz, dtype=np.float64)[..., [0, 1]]
    to_xy = np.asarray(to_xyz, dtype=np.float64)[..., [0, 1]]
    if from_xy.ndim == 1:
        from_xy = np.broadcast_to(from_xy, to_xy.shape)
    if to_xy.ndim == 1:
        to_xy = np.broadcast_to(to_xy, from_xy.shape)

    angle = np.full(from_xy.shape[0], np.nan, dtype=np.float64)
    finite = np.isfinite(from_xy).all(axis=1) & np.isfinite(to_xy).all(axis=1)
    from_norm = np.linalg.norm(from_xy, axis=1)
    to_norm = np.linalg.norm(to_xy, axis=1)
    valid = finite & (from_norm > eps) & (to_norm > eps)
    if not np.any(valid):
        return angle

    dot = np.sum(from_xy[valid] * to_xy[valid], axis=1) / (from_norm[valid] * to_norm[valid])
    cross = (
        from_xy[valid, 0] * to_xy[valid, 1]
        - from_xy[valid, 1] * to_xy[valid, 0]
    ) / (from_norm[valid] * to_norm[valid])
    angle[valid] = np.degrees(np.arctan2(cross, np.clip(dot, -1.0, 1.0)))
    return angle


def hip_xy_angles(rotation_matrices: np.ndarray, rotation_names: np.ndarray) -> np.ndarray:
    """Compute left/right XY hip angles from [N, T, 6, 3, 3] rotation matrices."""
    matrices = np.asarray(rotation_matrices, dtype=np.float64)
    names = {str(name): idx for idx, name in enumerate(rotation_names.astype(str))}
    required = ("left_hip", "right_hip")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Stage 3 rotation targets are missing hip names: {missing}")
    if matrices.ndim != 5 or matrices.shape[-2:] != (3, 3):
        raise ValueError(f"Expected [N, T, joint, 3, 3] rotation matrices, got {matrices.shape}")

    n, t = matrices.shape[:2]
    reference = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (n * t, 3))
    angles = np.full((n, t, len(ANGLE_NAMES)), np.nan, dtype=np.float64)
    for output_idx, side in enumerate(("left", "right")):
        thigh_axis = matrices[:, :, names[f"{side}_hip"], :, 2].reshape(n * t, 3)
        angles[:, :, output_idx] = signed_angle_xy_deg(reference, thigh_axis).reshape(n, t)
    return angles


def center_weights(window_size: int, floor: float) -> np.ndarray:
    weights = np.hanning(window_size)
    if window_size <= 1 or not np.isfinite(weights).all() or np.max(weights) <= 1e-12:
        weights = np.ones((window_size,), dtype=np.float64)
    weights = weights / np.max(weights)
    return np.maximum(weights, floor)


def fuse_trial_windows(
    pred: np.ndarray,
    gt: np.ndarray,
    subject_ids: np.ndarray,
    trial_ids: np.ndarray,
    cycle_ids: np.ndarray,
    splits: np.ndarray,
    domains: np.ndarray,
    weight_floor: float,
) -> pd.DataFrame:
    """Fuse only real-domain test windows into continuous trial trajectories."""
    test = np.where((splits.astype(str) == "test") & (domains.astype(str) == "real"))[0]
    weights = center_weights(pred.shape[1], weight_floor)
    rows: list[dict[str, Any]] = []

    groups = sorted({(str(subject_ids[i]), str(trial_ids[i])) for i in test})
    for subject, trial in groups:
        indices = [
            i for i in test
            if str(subject_ids[i]) == subject and str(trial_ids[i]) == trial
        ]
        pred_sum: dict[int, np.ndarray] = {}
        gt_sum: dict[int, np.ndarray] = {}
        weight_sum: dict[int, float] = {}
        overlap_count: dict[int, int] = {}
        for sample_idx in indices:
            start = int(cycle_ids[sample_idx])
            for local_frame, weight in enumerate(weights):
                frame = start + local_frame
                if frame not in pred_sum:
                    pred_sum[frame] = np.zeros((len(ANGLE_NAMES),), dtype=np.float64)
                    gt_sum[frame] = np.zeros((len(ANGLE_NAMES),), dtype=np.float64)
                    weight_sum[frame] = 0.0
                    overlap_count[frame] = 0
                pred_sum[frame] += pred[sample_idx, local_frame] * weight
                gt_sum[frame] += gt[sample_idx, local_frame] * weight
                weight_sum[frame] += float(weight)
                overlap_count[frame] += 1

        for frame in sorted(pred_sum):
            row: dict[str, Any] = {
                "subject_id": subject,
                "trial_id": trial,
                "frame": frame,
                "overlap_count": overlap_count[frame],
                "weight_sum": weight_sum[frame],
            }
            pred_frame = pred_sum[frame] / weight_sum[frame]
            gt_frame = gt_sum[frame] / weight_sum[frame]
            for idx, angle in enumerate(ANGLE_NAMES):
                row[f"pred_{angle}"] = float(pred_frame[idx])
                row[f"gt_{angle}"] = float(gt_frame[idx])
                row[f"error_{angle}"] = float(pred_frame[idx] - gt_frame[idx])
            rows.append(row)
    return pd.DataFrame(rows)


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    valid = np.isfinite(pred) & np.isfinite(gt)
    pred = pred[valid]
    gt = gt[valid]
    if len(pred) == 0:
        return {"rmse_deg": np.nan, "pcc": np.nan, "n": 0}
    rmse = float(np.sqrt(np.mean((pred - gt) ** 2)))
    pcc = float(np.corrcoef(pred, gt)[0, 1]) if len(pred) > 1 and np.std(pred) > 1e-12 and np.std(gt) > 1e-12 else np.nan
    return {"rmse_deg": rmse, "pcc": pcc, "n": int(len(pred))}


def load_paretic_info(path: Path) -> dict[str, dict[str, str]]:
    table = pd.read_csv(path, index_col=0)
    mapping: dict[str, dict[str, str]] = {}
    for subject, row in table.iterrows():
        mapping[str(subject)] = {
            side.lower(): "paretic" if int(row[side]) == 1 else "healthy"
            for side in ("Left", "Right")
        }
    return mapping


def build_side_detail(fused: pd.DataFrame, paretic: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in fused.itertuples(index=False):
        subject = str(row.subject_id)
        if subject not in paretic:
            raise KeyError(f"No Paretic_Info entry for {subject}")
        for side, angle in (("left", ANGLE_NAMES[0]), ("right", ANGLE_NAMES[1])):
            pred = float(getattr(row, f"pred_{angle}"))
            gt = float(getattr(row, f"gt_{angle}"))
            rows.append(
                {
                    "subject_id": subject,
                    "trial_id": str(row.trial_id),
                    "frame": int(row.frame),
                    "side": side,
                    "side_group": paretic[subject][side],
                    "angle": angle,
                    "pred_deg": pred,
                    "gt_deg": gt,
                    "error_deg": pred - gt,
                }
            )
    return pd.DataFrame(rows)


def summarize_side_metrics(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return pooled-frame metrics and equal-participant macro metrics by side group."""
    pooled_rows: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    for side_group in ("paretic", "healthy"):
        subset = detail[detail["side_group"] == side_group]
        pooled_rows.append({"side_group": side_group, "aggregation": "pooled_continuous_frames", **metrics(subset["pred_deg"], subset["gt_deg"])})
        for subject, subject_subset in subset.groupby("subject_id", sort=True):
            subject_rows.append({"side_group": side_group, "subject_id": subject, **metrics(subject_subset["pred_deg"], subject_subset["gt_deg"])})

    subject_df = pd.DataFrame(subject_rows)
    macro_rows: list[dict[str, Any]] = []
    for side_group, group in subject_df.groupby("side_group", sort=False):
        macro_rows.append(
            {
                "side_group": side_group,
                "aggregation": "equal_participant_mean",
                "rmse_deg": float(group["rmse_deg"].mean()),
                "pcc": float(group["pcc"].mean()),
                "n": int(group["n"].sum()),
                "num_participants": int(len(group)),
            }
        )
    return pd.DataFrame([*pooled_rows, *macro_rows]), subject_df


def evaluate_subject_dir(subject_dir: Path, weight_floor: float) -> pd.DataFrame:
    path = subject_dir / "stage3" / "stage3_predictions.npz"
    z = np.load(path, allow_pickle=True)
    required = {"pred_rotation_matrix", "gt_rotation_matrix", "rotation_joint_names", "subject_id", "trial_id", "cycle_id", "split"}
    missing = required.difference(z.files)
    if missing:
        raise KeyError(f"{path} lacks required arrays: {sorted(missing)}")

    pred = hip_xy_angles(z["pred_rotation_matrix"], z["rotation_joint_names"])
    gt = hip_xy_angles(z["gt_rotation_matrix"], z["rotation_joint_names"])
    domains = z["domain"].astype(str) if "domain" in z.files else np.full((len(pred),), "real", dtype=str)
    return fuse_trial_windows(
        pred,
        gt,
        z["subject_id"].astype(str),
        z["trial_id"].astype(str),
        z["cycle_id"].astype(int),
        z["split"].astype(str),
        domains,
        weight_floor,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", type=Path, required=True)
    parser.add_argument("--paretic_info", type=Path, default=DEFAULT_PARETIC_INFO)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--weight_floor", type=float, default=0.08)
    args = parser.parse_args()

    result_root = args.result_root.resolve()
    output_dir = (args.output_dir or result_root / "stage4_xy_hip_from_stage3_gt").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_dirs = sorted(path for path in result_root.glob("P*") if (path / "stage3" / "stage3_predictions.npz").exists())
    if not subject_dirs:
        raise FileNotFoundError(f"No P*/stage3/stage3_predictions.npz files beneath {result_root}")

    fused = pd.concat([evaluate_subject_dir(path, args.weight_floor) for path in subject_dirs], ignore_index=True)
    paretic = load_paretic_info(args.paretic_info.resolve())
    detail = build_side_detail(fused, paretic)
    summary, per_subject = summarize_side_metrics(detail)

    fused.to_csv(output_dir / "xy_hip_continuous_weighted_predictions_from_stage3_gt.csv", index=False)
    detail.to_csv(output_dir / "xy_hip_paretic_healthy_frame_errors.csv", index=False)
    summary.to_csv(output_dir / "xy_hip_paretic_healthy_metrics.csv", index=False)
    per_subject.to_csv(output_dir / "xy_hip_paretic_healthy_per_subject_metrics.csv", index=False)

    primary = summary[summary["aggregation"] == "equal_participant_mean"]
    pooled = summary[summary["aggregation"] == "pooled_continuous_frames"]
    lines = [
        "XY-plane hip Stage 4 evaluation from Stage 3 rotation outputs",
        "",
        "Angle definition: signed angle in the pelvis x/y plane from pelvis-forward [0, 1, 0] to the thigh long axis.",
        "Prediction source: Stage 3 pred_rotation_matrix.",
        "Ground-truth source: Stage 3 gt_rotation_matrix derived from gt_rot6d; no direct joint-position GT is used.",
        "Evaluation source: real-domain test windows only, fused to continuous trials using center-weighted Hann weights.",
        "Paretic_Info convention: 0 = healthy side; 1 = paretic side.",
        "",
        "Primary macro metrics",
        "Definition: compute one RMSE and PCC from each participant's continuous test-trial frames for the affected or healthy side, then take the arithmetic mean across the eight participants.",
        f"{'Side':<10} {'Macro RMSE (deg)':>18} {'Macro PCC':>12} {'Participants':>14}",
        "-" * 47,
    ]
    for row in primary.to_dict(orient="records"):
        lines.append(
            f"{row['side_group']:<10} {row['rmse_deg']:18.4f} {row['pcc']:12.4f} {int(row['num_participants']):14d}"
        )
    lines += ["", "Supplementary pooled continuous-frame metrics"]
    lines += [f"{'Side':<10} {'RMSE (deg)':>12} {'PCC':>10} {'Frames':>10}", "-" * 47]
    for row in pooled.to_dict(orient="records"):
        lines.append(f"{row['side_group']:<10} {row['rmse_deg']:12.4f} {row['pcc']:10.4f} {int(row['n']):10d}")
    (output_dir / "xy_hip_paretic_healthy_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "result_root": str(result_root),
                "paretic_info": str(args.paretic_info.resolve()),
                "subjects": [path.name for path in subject_dirs],
                "weighting": {"window": "Hann", "floor": args.weight_floor, "absolute_frame": "cycle_id + local_frame"},
                "prediction_source": "Stage 3 pred_rotation_matrix",
                "ground_truth_source": "Stage 3 gt_rotation_matrix derived from gt_rot6d",
                "plane": "XY transverse projected hip angle",
                "primary_metrics": "equal-participant arithmetic mean of side-specific continuous RMSE and PCC",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print((output_dir / "xy_hip_paretic_healthy_summary.txt").as_posix())
    print(primary.to_string(index=False))


if __name__ == "__main__":
    main()
