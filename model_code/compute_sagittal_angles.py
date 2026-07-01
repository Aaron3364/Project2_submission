"""Compute sagittal-plane lower-limb joint angles from pelvis-frame joints.

Input CSV files are expected to contain the ``all_lower_joint_gt`` pelvis-frame
joint coordinates.  Only the pelvis-frame y/z coordinates are used; global
coordinates and pelvis-frame x coordinates are intentionally ignored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


JOINTS = (
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_foot",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_foot",
)

ANGLE_COLUMNS = (
    "left_hip_sagittal_angle_deg",
    "left_knee_sagittal_angle_deg",
    "left_ankle_sagittal_angle_deg",
    "right_hip_sagittal_angle_deg",
    "right_knee_sagittal_angle_deg",
    "right_ankle_sagittal_angle_deg",
)


def _column_name(joint: str, axis: str) -> str:
    return f"all_lower_joint_gt_{joint}_pelvis_{axis}_mm"


def _yz(df: pd.DataFrame, joint: str) -> np.ndarray:
    names = [_column_name(joint, "y"), _column_name(joint, "z")]
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"missing required columns for {joint}: {', '.join(missing)}")
    return df[names].to_numpy(dtype=float)


def _signed_angle_deg(from_vec: np.ndarray, to_vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return signed 2D angle from ``from_vec`` to ``to_vec`` in degrees.

    Vectors are in pelvis sagittal coordinates ``[y, z]``.  The 2D cross product
    is positive for a counterclockwise rotation in that y/z plane.  Rows with a
    missing component or a zero-length vector are returned as NaN.
    """

    from_vec = np.asarray(from_vec, dtype=float)
    to_vec = np.asarray(to_vec, dtype=float)
    if from_vec.ndim == 1:
        from_vec = np.broadcast_to(from_vec, to_vec.shape)
    if to_vec.ndim == 1:
        to_vec = np.broadcast_to(to_vec, from_vec.shape)

    angle = np.full(from_vec.shape[0], np.nan, dtype=float)
    finite = np.isfinite(from_vec).all(axis=1) & np.isfinite(to_vec).all(axis=1)
    from_norm = np.linalg.norm(from_vec, axis=1)
    to_norm = np.linalg.norm(to_vec, axis=1)
    valid = finite & (from_norm > eps) & (to_norm > eps)
    if not np.any(valid):
        return angle

    dot = np.sum(from_vec[valid] * to_vec[valid], axis=1) / (from_norm[valid] * to_norm[valid])
    dot = np.clip(dot, -1.0, 1.0)
    cross = (
        from_vec[valid, 0] * to_vec[valid, 1]
        - from_vec[valid, 1] * to_vec[valid, 0]
    ) / (from_norm[valid] * to_norm[valid])
    angle[valid] = np.degrees(np.arctan2(cross, dot))
    return angle


def compute_sagittal_joint_angles(df: pd.DataFrame, sample_rate: float = 120) -> pd.DataFrame:
    """Compute left/right hip, knee, and ankle sagittal angles.

    The sagittal plane is the pelvis y/z plane, where +y is anterior and +z is
    proximal/up.  x coordinates are not read.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    points = {joint: _yz(df, joint) for joint in JOINTS}
    out = pd.DataFrame(
        {
            "frame_index": np.arange(len(df), dtype=int),
            "time_s": np.arange(len(df), dtype=float) / float(sample_rate),
        }
    )

    pelvis_down = np.array([0.0, -1.0])
    for side in ("left", "right"):
        hip = points[f"{side}_hip"]
        knee = points[f"{side}_knee"]
        ankle = points[f"{side}_ankle"]
        foot_point = points[f"{side}_foot"]

        thigh = knee - hip
        shank = ankle - knee
        foot = foot_point - ankle

        # Hip: signed angle from pelvis vertical down to thigh.  With +y forward,
        # anterior thigh rotation (hip flexion) is positive.
        out[f"{side}_hip_sagittal_angle_deg"] = _signed_angle_deg(pelvis_down, thigh)

        # Knee: flexion angle.  Straight thigh/shank alignment is 0 deg, and
        # sagittal-plane bending increases the value.  The signed atan2 result is
        # converted to magnitude so flexion is positive for either limb.
        out[f"{side}_knee_sagittal_angle_deg"] = np.abs(_signed_angle_deg(thigh, shank))

        # Ankle: signed relative angle from shank vector to foot vector in the
        # pelvis y/z plane.  Zero means the ankle-to-foot vector is aligned with
        # the knee-to-ankle shank vector in this projected plane.
        out[f"{side}_ankle_sagittal_angle_deg"] = _signed_angle_deg(shank, foot)

    return out[["frame_index", "time_s", *ANGLE_COLUMNS]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute sagittal hip/knee/ankle angles from all_lower_joint_gt pelvis-frame coordinates."
    )
    parser.add_argument("input_csv", type=Path, help="Input all_lower_joint_gt CSV")
    parser.add_argument("output_csv", type=Path, help="Output sagittal-angle CSV")
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=120.0,
        help="Sampling rate in Hz used for time_s = frame_index / sample_rate (default: 120)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_csv)
    angles = compute_sagittal_joint_angles(df, sample_rate=args.sample_rate)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    angles.to_csv(args.output_csv, index=False, na_rep="NaN")


if __name__ == "__main__":
    main()
