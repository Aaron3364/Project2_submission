"""Mixed real + virtual two-shank IMU Stage1-Stage4 training.

Real IMU source:
    data/processed_s1s2_mocap_s3_frame_gravity_removed

Virtual IMU source:
    pelvis_relative_virtual_imu

Both domains use two shank IMUs with:
    acc xyz + orientation matrix 3x3 = 12D per IMU, 24D total.

Domain-aware input:
    [IMU 24D, domain one-hot 2D]
    real    = [1, 0]
    virtual = [0, 1]

Training/validation/test can all use mixed real + virtual windows.  When
``--real_split_unit trial --virtual_split_unit trial`` is used, both domains are
first split by whole trials and only then converted into sliding windows.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from model_stage1 import Stage1TCNBiGRU
from model_stage2 import Stage2ResidualBiGRUAttention
from model_stage3 import Stage3TCNBiGRURot6D
from rotation_utils import rot6d_to_matrix
from run_s1s2_mocap_s3_frame_stage1234 import (
    ROTATION_NAMES,
    STAGE2_NAMES,
    interp_columns,
    load_cache as load_real_cache,
    save_cache as save_real_cache,
    build_window_dataset as build_real_window_dataset,
    patient_internal_trial_split,
    patient_internal_window_split,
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
    quaternion_wxyz_to_matrix,
    rmse,
    rot6d_to_angles,
    save_stage4_csv,
    set_seed,
    write_json,
)
from torch.utils.data import DataLoader
from run_single_gait_cycle_stage1234 import ArrayDataset


def make_loaders(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, valid_idx: np.ndarray, batch_size: int) -> tuple[DataLoader, DataLoader]:
    return (
        DataLoader(ArrayDataset(x[train_idx], y[train_idx]), batch_size=batch_size, shuffle=True),
        DataLoader(ArrayDataset(x[valid_idx], y[valid_idx]), batch_size=batch_size, shuffle=False),
    )


def find_label_path(kind: str, subject: str, condition: str, trial: str) -> Path:
    trial_condition = "with_cane" if trial[6:8] == "01" else "without_cane" if trial[6:8] == "02" else condition
    conditions = [condition]
    if trial_condition not in conditions:
        conditions.append(trial_condition)
    if kind == "pos":
        candidates = []
        for cond in conditions:
            rel = Path("pelvis_relative_coordinates") / cond / f"{trial}_pelvis_relative_coordinates.csv"
            candidates.extend([
                Path("data") / "all_subject_pelvis_relative_coordinates" / subject / cond / f"{trial}_pelvis_relative_coordinates.csv",
                Path("all_subject_pelvis_relative_coordinates") / subject / cond / f"{trial}_pelvis_relative_coordinates.csv",
                Path("Yan_Stroke Experiment Data") / subject / "patient_kinematics" / rel,
                Path("Yan_Stroke Experiment Data") / subject / "Patient Kinematics" / rel,
            ])
    elif kind == "lower":
        candidates = []
        for cond in conditions:
            rel = Path("all_lower_joint_gt") / cond / f"{trial}_all_lower_joint_gt.csv"
            candidates.extend([
                Path("data") / "all_subject_all_lower_joint_gt" / subject / cond / f"{trial}_all_lower_joint_gt.csv",
                Path("all_subject_all_lower_joint_gt") / subject / cond / f"{trial}_all_lower_joint_gt.csv",
                Path("Yan_Stroke Experiment Data") / subject / "patient_kinematics" / rel,
                Path("Yan_Stroke Experiment Data") / subject / "Patient Kinematics" / rel,
            ])
    elif kind == "rot":
        candidates = []
        for cond in conditions:
            candidates.extend([
                Path("data") / "all_subject_lower_limb_rotation_6d" / subject / cond / f"{trial}_lower_limb_rotation_6d.csv",
                Path("all_subject_lower_limb_rotation_6d") / subject / cond / f"{trial}_lower_limb_rotation_6d.csv",
                Path("Yan_Stroke Experiment Data") / subject / "patient_kinematics" / "all_lower_limb_rotation_6d" / cond / f"{trial}_lower_limb_rotation_6d.csv",
                Path("Yan_Stroke Experiment Data") / subject / "Patient Kinematics" / "all_lower_limb_rotation_6d" / cond / f"{trial}_lower_limb_rotation_6d.csv",
            ])
    else:
        raise ValueError(kind)
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"missing {kind} label for {subject}/{condition}/{trial}: {[str(p) for p in candidates]}")


def load_labels(
    subject: str,
    condition: str,
    trial: str,
    query_frame_idx: np.ndarray,
    stage1_label_set: str = "shank_foot",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_df = pd.read_csv(find_label_path("pos", subject, condition, trial))
    lower_df = pd.read_csv(find_label_path("lower", subject, condition, trial))
    rot_df = pd.read_csv(find_label_path("rot", subject, condition, trial))
    if stage1_label_set == "shank_foot":
        pos_cols = [f"{name}_pelvis_{axis}_mm" for name in stage1_names_for_set(stage1_label_set) for axis in ("x", "y", "z")]
        y1 = interp_columns(pos_df, "frame", pos_cols, query_frame_idx)
    elif stage1_label_set == "knee_ankle":
        pos_cols = [
            f"all_lower_joint_gt_{name}_pelvis_{axis}_mm"
            for name in stage1_names_for_set(stage1_label_set)
            for axis in ("x", "y", "z")
        ]
        y1 = interp_columns(lower_df, "frame", pos_cols, query_frame_idx)
    else:
        raise ValueError(f"Unsupported stage1_label_set={stage1_label_set!r}")
    lower_cols = [f"all_lower_joint_gt_{name}_pelvis_{axis}_mm" for name in STAGE2_NAMES for axis in ("x", "y", "z")]
    rot_cols = [f"{name}_rot6d_{i}" for name in ROTATION_NAMES for i in range(6)]
    y2 = interp_columns(lower_df, "frame", lower_cols, query_frame_idx)
    y3 = interp_columns(rot_df, "frame_index", rot_cols, query_frame_idx)
    return y1.astype(np.float32), y2.astype(np.float32), y3.astype(np.float32)


def build_virtual_trial(path: Path, stage1_label_set: str = "shank_foot") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    df = pd.read_csv(path)
    subject = str(df["subject"].dropna().astype(str).iloc[0]) if "subject" in df.columns else path.parts[-3]
    condition = str(df["condition"].dropna().astype(str).iloc[0]) if "condition" in df.columns else path.parts[-2]
    trial = str(df["trial"].dropna().astype(str).iloc[0]) if "trial" in df.columns else path.name.split("_virtual_imu")[0]
    q_left = df[["left_shank_qw", "left_shank_qx", "left_shank_qy", "left_shank_qz"]].to_numpy(dtype=np.float32)
    q_right = df[["right_shank_qw", "right_shank_qx", "right_shank_qy", "right_shank_qz"]].to_numpy(dtype=np.float32)
    r_left = quaternion_wxyz_to_matrix(q_left).reshape(len(df), 9)
    r_right = quaternion_wxyz_to_matrix(q_right).reshape(len(df), 9)
    x = np.concatenate(
        [
            df[["left_shank_acc_x", "left_shank_acc_y", "left_shank_acc_z"]].to_numpy(dtype=np.float32),
            r_left,
            df[["right_shank_acc_x", "right_shank_acc_y", "right_shank_acc_z"]].to_numpy(dtype=np.float32),
            r_right,
        ],
        axis=-1,
    ).astype(np.float32)
    query = pd.to_numeric(df["frame"], errors="coerce").to_numpy(dtype=np.float64)
    y1, y2, y3 = load_labels(subject, condition, trial, query, stage1_label_set)
    angles = rot6d_to_angles(y3.reshape(1, len(df), 6, 6), ROTATION_NAMES)[0].astype(np.float32)
    meta = {"subject_id": subject, "condition": condition, "trial_id": trial, "path": str(path)}
    return x, y1, y2, y3, angles, meta


def build_virtual_windows(root: Path, seq_len: int, stride: int, seed: int, split_unit: str, stage1_label_set: str = "shank_foot") -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    xs, y1s, y2s, y3s, angles = [], [], [], [], []
    rows = []
    skipped = []
    files = sorted(root.glob("P*/*/*_virtual_imu_from_pelvis_relative.csv"), key=lambda p: str(p).lower())
    for path in files:
        try:
            x, y1, y2, y3, ang, meta = build_virtual_trial(path, stage1_label_set)
        except Exception as exc:
            skipped.append({"path": str(path), "skip_reason": str(exc)})
            continue
        n = x.shape[0]
        for start in range(0, n - seq_len + 1, stride):
            end = start + seq_len
            sample_id = f"virtual_{meta['subject_id']}_{meta['condition']}_{meta['trial_id']}_w{start:05d}"
            xs.append(x[start:end])
            y1s.append(y1[start:end])
            y2s.append(y2[start:end])
            y3s.append(y3[start:end])
            angles.append(ang[start:end])
            rows.append({**meta, "sample_id": sample_id, "window_start": start, "window_end": end, "domain": "virtual"})
    if not xs:
        raise RuntimeError("No virtual windows built")
    raw_index = pd.DataFrame(rows)
    if split_unit == "window":
        index = patient_internal_window_split(raw_index, seed)
    elif split_unit == "trial":
        index = patient_internal_trial_split(raw_index, seed)
    else:
        raise ValueError(f"Unsupported virtual split_unit={split_unit!r}; expected 'window' or 'trial'.")
    index["domain"] = "virtual"
    order = [rows.index(next(r for r in rows if r["sample_id"] == sid)) for sid in index["sample_id"]]
    data = {
        "x": np.stack([xs[i] for i in order]).astype(np.float32),
        "y1": np.stack([y1s[i] for i in order]).astype(np.float32),
        "y2": np.stack([y2s[i] for i in order]).astype(np.float32),
        "y3": np.stack([y3s[i] for i in order]).astype(np.float32),
        "angles": np.stack([angles[i] for i in order]).astype(np.float32),
        "sample_id": index["sample_id"].astype(str).to_numpy(),
        "subject_id": index["subject_id"].astype(str).to_numpy(),
        "condition": index["condition"].astype(str).to_numpy(),
        "trial_id": index["trial_id"].astype(str).to_numpy(),
        "cycle_id": index["window_start"].astype(int).to_numpy(),
        "path": index["path"].astype(str).to_numpy(),
    }
    return data, index, pd.DataFrame(skipped)


def build_virtual_real_definition_windows(root: Path, seq_len: int, stride: int, seed: int, split_unit: str, stage1_label_set: str = "shank_foot") -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    data, index, skipped = build_real_window_dataset(root, seq_len, stride, seed, split_unit, stage1_label_set)
    index = index.copy()
    index["domain"] = "virtual"
    prefixed_ids = np.asarray([f"virtual_{sample_id}" for sample_id in data["sample_id"].astype(str)])
    data = dict(data)
    data["sample_id"] = prefixed_ids
    index["sample_id"] = prefixed_ids
    return data, index, skipped


def build_virtual_windows_auto(root: Path, seq_len: int, stride: int, seed: int, split_unit: str, stage1_label_set: str = "shank_foot") -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    if (root / "all_samples.txt").exists():
        data, index, skipped = build_virtual_real_definition_windows(root, seq_len, stride, seed, split_unit, stage1_label_set)
        return data, index, skipped, "real_definition_npz"
    data, index, skipped = build_virtual_windows(root, seq_len, stride, seed, split_unit, stage1_label_set)
    return data, index, skipped, "legacy_pelvis_relative_csv"


def save_virtual_cache(path: Path, data: dict[str, Any], index: pd.DataFrame, skipped: pd.DataFrame) -> None:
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
        index_json=index.to_json(orient="records", force_ascii=False),
        skipped_json=skipped.to_json(orient="records", force_ascii=False),
    )


def load_virtual_cache(path: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    from io import StringIO

    z = np.load(path, allow_pickle=True)
    data = {k: z[k].astype(np.float32) for k in ("x", "y1", "y2", "y3", "angles")}
    for k in ("sample_id", "subject_id", "condition", "trial_id", "path"):
        data[k] = z[k].astype(str)
    data["cycle_id"] = z["cycle_id"].astype(int)
    return data, pd.read_json(StringIO(str(z["index_json"].item())), orient="records"), pd.read_json(StringIO(str(z["skipped_json"].item())), orient="records")


def append_domain_flag(x: np.ndarray, domain: str) -> np.ndarray:
    if domain == "real":
        flag = np.array([1.0, 0.0], dtype=np.float32)
    elif domain == "virtual":
        flag = np.array([0.0, 1.0], dtype=np.float32)
    else:
        raise ValueError(domain)
    flags = np.broadcast_to(flag, (x.shape[0], x.shape[1], 2)).astype(np.float32)
    return np.concatenate([x, flags], axis=-1).astype(np.float32)


def concat_metadata(real: dict[str, Any], virt: dict[str, Any]) -> dict[str, np.ndarray]:
    out = {}
    n_real = len(real["sample_id"])
    n_virt = len(virt["sample_id"])
    for key in ("sample_id", "subject_id", "condition", "trial_id", "cycle_id", "path"):
        out[key] = np.concatenate([real[key], virt[key]])
    out["domain"] = np.concatenate([np.full(n_real, "real"), np.full(n_virt, "virtual")])
    return out


def parse_subject_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def subset_window_data(data: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    return {key: value[mask] for key, value in data.items()}


def filter_subjects_from_domain(
    data: dict[str, Any],
    index: pd.DataFrame,
    excluded_subjects: list[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    if not excluded_subjects:
        return data, index
    subjects = index["subject_id"].astype(str)
    keep = ~subjects.isin(excluded_subjects).to_numpy()
    return subset_window_data(data, keep), index.loc[keep].reset_index(drop=True)


def assign_real_holdout_subject_split(
    index: pd.DataFrame,
    test_subject: str,
    valid_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Make one real-IMU subject test-only and split the rest into train/valid.

    The split is still window-level inside each non-test subject, matching the
    original mixed-real/virtual experiment family, but no window from the test
    subject can enter train or validation.
    """
    if not (0.0 < valid_ratio < 1.0):
        raise ValueError(f"valid_ratio must be in (0, 1), got {valid_ratio}")
    out = index.copy()
    out["split"] = ""
    subject = out["subject_id"].astype(str)
    test_mask = subject == test_subject
    if not test_mask.any():
        raise ValueError(f"test subject {test_subject!r} was not found in real IMU windows")
    out.loc[test_mask, "split"] = "test"

    rng = np.random.default_rng(seed)
    for subject_id, group in out.loc[~test_mask].groupby("subject_id", sort=True):
        positions = group.index.to_numpy()
        rng.shuffle(positions)
        if len(positions) <= 1:
            n_valid = 0
        else:
            n_valid = max(1, int(round(len(positions) * valid_ratio)))
            n_valid = min(n_valid, len(positions) - 1)
        valid_positions = positions[:n_valid]
        train_positions = positions[n_valid:]
        out.loc[train_positions, "split"] = "train"
        out.loc[valid_positions, "split"] = "valid"

    if (out["split"] == "").any():
        raise RuntimeError("internal error: some real windows were not assigned to a split")
    if (out.loc[subject == test_subject, "split"] != "test").any():
        raise RuntimeError(f"{test_subject} leaked outside the test split")
    if (out.loc[subject != test_subject, "split"] == "test").any():
        raise RuntimeError("non-test subjects leaked into the test split")
    return out


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("stage1", "stage2", "stage3", "stage4"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stage1_names = stage1_names_for_set(args.stage1_label_set)

    real_cache = cache_dir / f"s1s2_mocap_s3_frame_{args.stage1_label_set}_w{args.seq_len}_s{args.stride}_seed{args.seed}_{args.real_split_unit}split.npz"
    if args.rebuild_cache or not real_cache.exists():
        real_data, real_index, real_skipped = build_real_window_dataset(Path(args.real_data_root), args.seq_len, args.stride, args.seed, args.real_split_unit, args.stage1_label_set)
        save_real_cache(real_cache, real_data, real_index, real_skipped)
    else:
        real_data, real_index, real_skipped = load_real_cache(real_cache)

    virtual_root = Path(args.virtual_data_root)
    virtual_cache_kind = "realdef" if (virtual_root / "all_samples.txt").exists() else "legacy"
    virtual_cache = cache_dir / f"virtual_{virtual_cache_kind}_2shank_{args.stage1_label_set}_w{args.seq_len}_s{args.stride}_seed{args.seed}_{args.virtual_split_unit}split.npz"
    if args.rebuild_cache or not virtual_cache.exists():
        virtual_data, virtual_index, virtual_skipped, virtual_format = build_virtual_windows_auto(virtual_root, args.seq_len, args.stride, args.seed, args.virtual_split_unit, args.stage1_label_set)
        save_virtual_cache(virtual_cache, virtual_data, virtual_index, virtual_skipped)
    else:
        virtual_data, virtual_index, virtual_skipped = load_virtual_cache(virtual_cache)
        virtual_format = "real_definition_npz" if virtual_cache_kind == "realdef" else "legacy_pelvis_relative_csv"

    test_real_subject = args.test_real_subject.strip() if args.test_real_subject else ""
    excluded_real_subjects = parse_subject_list(args.exclude_real_subjects)
    real_data, real_index = filter_subjects_from_domain(real_data, real_index, excluded_real_subjects)
    excluded_virtual_subjects = parse_subject_list(args.exclude_virtual_subjects)
    if test_real_subject:
        real_index = assign_real_holdout_subject_split(
            real_index,
            test_real_subject,
            args.valid_ratio_remaining_real,
            args.seed,
        )
        if args.exclude_test_subject_virtual and test_real_subject not in excluded_virtual_subjects:
            excluded_virtual_subjects.append(test_real_subject)

    if args.virtual_train_only:
        virtual_index = virtual_index.copy()
        virtual_index["split"] = "train"
        virtual_index["domain"] = "virtual"

    if excluded_virtual_subjects:
        virtual_data, virtual_index = filter_subjects_from_domain(virtual_data, virtual_index, excluded_virtual_subjects)
        virtual_index["split"] = "train"
        virtual_index["domain"] = "virtual"

    if args.no_virtual_pretrain:
        virtual_index = virtual_index.iloc[0:0].copy()
        virtual_data = {key: value[:0] for key, value in virtual_data.items()}

    real_x = append_domain_flag(real_data["x"], "real")
    virtual_x = append_domain_flag(virtual_data["x"], "virtual")
    x = np.concatenate([real_x, virtual_x], axis=0)
    y1 = np.concatenate([real_data["y1"], virtual_data["y1"]], axis=0)
    y2 = np.concatenate([real_data["y2"], virtual_data["y2"]], axis=0)
    y3 = np.concatenate([real_data["y3"], virtual_data["y3"]], axis=0)
    angles = np.concatenate([real_data["angles"], virtual_data["angles"]], axis=0)
    meta = concat_metadata(real_data, virtual_data)

    n_real = len(real_data["sample_id"])
    n_virtual = len(virtual_data["sample_id"])
    real_split = real_index["split"].to_numpy()
    virtual_split = virtual_index["split"].to_numpy()
    train_idx = np.concatenate([np.where(real_split == "train")[0], n_real + np.where(virtual_split == "train")[0]])
    valid_idx = np.concatenate([np.where(real_split == "valid")[0], n_real + np.where(virtual_split == "valid")[0]])
    test_idx = np.concatenate([np.where(real_split == "test")[0], n_real + np.where(virtual_split == "test")[0]])
    real_test_idx = np.where(real_split == "test")[0]
    virtual_test_idx = n_real + np.where(virtual_split == "test")[0]
    if test_real_subject:
        assert len(test_idx) == len(real_test_idx), "test_real_subject mode expects real IMU test windows only"
        assert np.all(meta["subject_id"][test_idx] == test_real_subject)
        assert not np.any(meta["subject_id"][train_idx] == test_real_subject)
        assert not np.any(meta["subject_id"][valid_idx] == test_real_subject)
    if excluded_real_subjects:
        for excluded_subject in excluded_real_subjects:
            assert not np.any(meta["subject_id"] == excluded_subject), f"{excluded_subject} leaked into merged data"
    if excluded_virtual_subjects:
        train_virtual_subjects = set(meta["subject_id"][train_idx][meta["domain"][train_idx] == "virtual"].astype(str))
        leaked = sorted(train_virtual_subjects.intersection(excluded_virtual_subjects))
        if leaked:
            raise RuntimeError(f"Excluded virtual subjects leaked into training: {leaked}")
    assert x.shape[1:] == (args.seq_len, 26)
    split_all = np.full((len(x),), "unused", dtype=object)
    split_all[train_idx] = "train"
    split_all[valid_idx] = "valid"
    split_all[test_idx] = "test"

    real_index.to_csv(out / "real_window_index_with_split.csv", index=False)
    virtual_index.to_csv(out / "virtual_window_index_with_split.csv", index=False)
    real_skipped.to_csv(out / "real_skipped_trials.csv", index=False)
    virtual_skipped.to_csv(out / "virtual_skipped_trials.csv", index=False)
    real_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(out / "real_split_report_by_subject.csv", index=False)
    virtual_index.groupby(["subject_id", "split"]).size().unstack(fill_value=0).reset_index().to_csv(out / "virtual_split_report_by_subject.csv", index=False)
    pd.DataFrame(
        [
            {"domain": "real", "split": split, "windows": int(np.sum(real_split == split))}
            for split in ("train", "valid", "test")
        ]
        + [
            {"domain": "virtual", "split": split, "windows": int(np.sum(virtual_split == split))}
            for split in ("train", "valid", "test")
        ]
    ).to_csv(out / "split_report_by_domain.csv", index=False)
    write_json(
        out / "config_used.json",
        {
            "experiment": "mixed_real_virtual_2shank_domain_aware_trial_split_w120",
            "real_data_root": args.real_data_root,
            "virtual_data_root": args.virtual_data_root,
            "virtual_data_format": virtual_format,
            "stage1_label_set": args.stage1_label_set,
            "stage1_labels": stage1_names,
            "domain_aware": "one-hot appended per frame: real=[1,0], virtual=[0,1]",
            "split_mode": "real_test_subject_holdout" if test_real_subject else "patient_internal_random_70_15_15_by_domain_trial_first",
            "real_split_unit": args.real_split_unit,
            "virtual_split_unit": args.virtual_split_unit,
            "test_real_subject": test_real_subject or None,
            "valid_ratio_remaining_real": args.valid_ratio_remaining_real if test_real_subject else None,
            "excluded_real_subjects": excluded_real_subjects,
            "excluded_virtual_subjects": excluded_virtual_subjects,
            "virtual_train_only": bool(args.virtual_train_only),
            "no_virtual_pretrain": bool(args.no_virtual_pretrain),
            "train": "real train windows only" if args.no_virtual_pretrain else "real train windows + virtual train windows",
            "validation": "real validation windows only" if args.no_virtual_pretrain else "real validation windows + virtual validation windows",
            "test": "real test windows only" if args.no_virtual_pretrain else "real test windows + virtual test windows",
            "seq_len": args.seq_len,
            "stride": args.stride,
            "counts": {
                "real_windows": n_real,
                "virtual_windows": n_virtual,
                "train_windows": int(len(train_idx)),
                "valid_windows": int(len(valid_idx)),
                "test_windows": int(len(test_idx)),
                "real_train_windows": int(np.sum(real_split == "train")),
                "real_valid_windows": int(np.sum(real_split == "valid")),
                "real_test_windows": int(np.sum(real_split == "test")),
                "virtual_train_windows": int(np.sum(virtual_split == "train")),
                "virtual_valid_windows": int(np.sum(virtual_split == "valid")),
                "virtual_test_windows": int(np.sum(virtual_split == "test")),
            },
            "stage_dims": {
                "stage1": "[120,26] -> [120,12]",
                "stage2": "[120,38] -> [120,24]",
                "stage3": "[120,50] -> [120,36]",
            },
            "training": vars(args),
        },
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Loaded real={n_real}, virtual={n_virtual}; train={len(train_idx)}, valid={len(valid_idx)}, test={len(test_idx)}")
    print(f"Shapes: x={x.shape}, y1={y1.shape}, y2={y2.shape}, y3={y3.shape}; device={device}")

    # Stage 1
    x_scaler1 = Scaler.fit(x[train_idx], axes=(0, 1))
    y1_flat = y1.reshape(len(x), -1)
    y_scaler1 = Scaler.fit(y1_flat[train_idx], axes=(0,))
    x1 = x_scaler1.transform(x)
    y1_scaled = y_scaler1.transform(y1_flat)
    model1 = Stage1TCNBiGRU(input_dim=26, output_dim=args.seq_len * 12, tcn_channels=args.tcn_channels, gru_hidden_size=args.gru_hidden_size, dropout=args.dropout, readout="attention")
    print("\nStage 1 training")
    loader_train, loader_valid = make_loaders(x1, y1_scaled, train_idx, valid_idx, args.batch_size)
    model1, _ = train_model_seq(model1, loader_train, loader_valid, device, args.seq_len, args.max_epochs, args.patience, args.learning_rate, args.weight_decay, args.gradient_clip_norm, out / "stage1")
    torch.save(model1.state_dict(), out / "stage1" / "best_model.pt")
    pred1 = y_scaler1.inverse(predict(model1, x1, device, args.batch_size)).reshape(len(x), args.seq_len, 12)
    metrics1 = {"rmse_mm": rmse(pred1[test_idx], y1[test_idx]), "mae_mm": mae(pred1[test_idx], y1[test_idx]), "test_windows": int(len(test_idx))}
    write_json(out / "stage1" / "test_metrics.json", metrics1)
    np.savez_compressed(out / "stage1" / "stage1_predictions.npz", pred_positions=pred1.reshape(len(x), args.seq_len, 4, 3), gt_positions=y1.reshape(len(x), args.seq_len, 4, 3), domain=meta["domain"], sample_id=meta["sample_id"], subject_id=meta["subject_id"], trial_id=meta["trial_id"], cycle_id=meta["cycle_id"], split=split_all, position_names=np.asarray(stage1_names))

    # Stage 2
    stage2_input = np.concatenate([x, pred1], axis=-1)
    assert stage2_input.shape[-1] == 38
    x_scaler2 = Scaler.fit(stage2_input[train_idx], axes=(0, 1))
    y2_flat = y2.reshape(len(x), -1)
    y_scaler2 = Scaler.fit(y2_flat[train_idx], axes=(0,))
    x2 = x_scaler2.transform(stage2_input)
    y2_scaled = y_scaler2.transform(y2_flat)
    model2 = Stage2ResidualBiGRUAttention(input_dim=38, output_dim=args.seq_len * 24, projection_dim=args.tcn_channels, gru_hidden_size=args.gru_hidden_size, dropout=args.dropout)
    print("\nStage 2 training")
    loader_train, loader_valid = make_loaders(x2, y2_scaled, train_idx, valid_idx, args.batch_size)
    model2, _ = train_model_seq(model2, loader_train, loader_valid, device, args.seq_len, args.max_epochs, args.patience, args.learning_rate, args.weight_decay, args.gradient_clip_norm, out / "stage2")
    torch.save(model2.state_dict(), out / "stage2" / "best_model.pt")
    pred2 = y_scaler2.inverse(predict(model2, x2, device, args.batch_size)).reshape(len(x), args.seq_len, 24)
    metrics2 = {"rmse_mm": rmse(pred2[test_idx], y2[test_idx]), "mae_mm": mae(pred2[test_idx], y2[test_idx]), "mpjpe_mm": mpjpe(pred2[test_idx].reshape(-1, 8, 3), y2[test_idx].reshape(-1, 8, 3)), "test_windows": int(len(test_idx))}
    write_json(out / "stage2" / "test_metrics.json", metrics2)
    np.savez_compressed(out / "stage2" / "stage2_predictions.npz", pred_lower_joints=pred2.reshape(len(x), args.seq_len, 8, 3), gt_lower_joints=y2.reshape(len(x), args.seq_len, 8, 3), domain=meta["domain"], sample_id=meta["sample_id"], subject_id=meta["subject_id"], trial_id=meta["trial_id"], cycle_id=meta["cycle_id"], split=split_all)

    # Stage 3
    stage3_input = np.concatenate([x, pred2], axis=-1)
    assert stage3_input.shape[-1] == 50
    x_scaler3 = Scaler.fit(stage3_input[train_idx], axes=(0, 1))
    x3 = x_scaler3.transform(stage3_input)
    y3_flat = y3.reshape(len(x), -1).astype(np.float32)
    model3 = Stage3TCNBiGRURot6D(input_dim=50, output_dim=args.seq_len * 36, tcn_channels=args.tcn_channels, gru_hidden_size=args.gru_hidden_size, dropout=args.dropout, readout="attention")
    print("\nStage 3 training")
    loader_train, loader_valid = make_loaders(x3, y3_flat, train_idx, valid_idx, args.batch_size)
    model3, _ = train_model_seq(model3, loader_train, loader_valid, device, args.seq_len, args.max_epochs, args.patience, args.learning_rate, args.weight_decay, args.gradient_clip_norm, out / "stage3", loss_extra="rot6d_geo")
    torch.save(model3.state_dict(), out / "stage3" / "best_model.pt")
    pred3 = predict(model3, x3, device, args.batch_size).reshape(len(x), args.seq_len, 6, 6)
    gt3 = y3.reshape(len(x), args.seq_len, 6, 6)
    geo_mean, geo_per = geodesic_deg(pred3[test_idx], gt3[test_idx])
    metrics3 = {"rot6d_rmse": rmse(pred3[test_idx], gt3[test_idx]), "rot6d_mae": mae(pred3[test_idx], gt3[test_idx]), "geodesic_error_deg": geo_mean, "per_joint_geodesic_error_deg": geo_per, "test_windows": int(len(test_idx))}
    write_json(out / "stage3" / "test_metrics.json", metrics3)
    with torch.no_grad():
        pred_R = rot6d_to_matrix(torch.tensor(pred3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(x), args.seq_len, 6, 3, 3)
        gt_R = rot6d_to_matrix(torch.tensor(gt3.reshape(-1, 6, 6), dtype=torch.float32)).numpy().reshape(len(x), args.seq_len, 6, 3, 3)
    np.savez_compressed(out / "stage3" / "stage3_predictions.npz", pred_rot6d=pred3, gt_rot6d=gt3, pred_rotation_matrix=pred_R, gt_rotation_matrix=gt_R, domain=meta["domain"], sample_id=meta["sample_id"], subject_id=meta["subject_id"], trial_id=meta["trial_id"], cycle_id=meta["cycle_id"], split=split_all, rotation_joint_names=np.asarray(ROTATION_NAMES))

    # Stage 4 real test only
    pred_angles = rot6d_to_angles(pred3, ROTATION_NAMES)
    overall4, per4 = angle_metrics(pred_angles[test_idx], angles[test_idx], ANGLE_NAMES)
    write_json(out / "stage4" / "test_metrics.json", {"overall": overall4, "per_angle": per4})
    pd.DataFrame(per4).to_csv(out / "stage4" / "per_angle_metrics.csv", index=False)
    save_stage4_csv(out / "stage4" / "stage4_angle_predictions.csv", pred_angles[test_idx], angles[test_idx], meta["sample_id"][test_idx], meta["subject_id"][test_idx], meta["trial_id"][test_idx], meta["cycle_id"][test_idx], ANGLE_NAMES)
    maybe_plot_stage4(out / "stage4", pred_angles[test_idx], angles[test_idx], ANGLE_NAMES, "Mixed real+virtual domain-aware Stage4 real test")

    if test_real_subject:
        split_description = (
            f"- Split mode: real test-subject holdout.\n"
            f"- Test: all real IMU windows from {test_real_subject} only = {len(test_idx)}.\n"
            f"- Validation: real IMU windows from remaining subjects only, valid ratio = {args.valid_ratio_remaining_real:.2f}, count = {len(valid_idx)}.\n"
            f"- Train: real IMU train windows from remaining subjects + virtual train windows = {len(train_idx)}.\n"
            f"- Excluded real subjects: {', '.join(excluded_real_subjects) if excluded_real_subjects else 'none'}.\n"
            f"- Excluded virtual subjects from training: {', '.join(excluded_virtual_subjects) if excluded_virtual_subjects else 'none'}.\n"
            f"- Virtual train-only: {bool(args.virtual_train_only)}.\n"
            f"- Safety check: no {test_real_subject} real or virtual windows are used in train/validation.\n"
        )
    else:
        split_description = (
            f"- Split mode: patient-internal random 70/15/15, split first then windowing.\n"
            f"- Real split unit: {args.real_split_unit}; virtual split unit: {args.virtual_split_unit}.\n"
            f"- Train: real train windows + virtual train windows = {len(train_idx)}\n"
            f"- Validation: real validation windows + virtual validation windows = {len(valid_idx)}\n"
            f"- Test: real test windows + virtual test windows = {len(test_idx)}\n"
            f"- Real train/valid/test windows: {int(np.sum(real_split == 'train'))}/{int(np.sum(real_split == 'valid'))}/{int(np.sum(real_split == 'test'))}\n"
            f"- Virtual train/valid/test windows: {int(np.sum(virtual_split == 'train'))}/{int(np.sum(virtual_split == 'valid'))}/{int(np.sum(virtual_split == 'test'))}\n"
        )

    summary = f"""Mixed Real + Virtual 2-Shank Domain-Aware Stage1-Stage4

Output dir: {out}

Data:
- Real IMU: {args.real_data_root}
- Virtual IMU: {args.virtual_data_root}
- Virtual format: {virtual_format}
- Stage1 label set: {args.stage1_label_set} ({", ".join(stage1_names)})
- Real windows: {n_real}
- Virtual windows: {n_virtual}
- Real skipped trials: {len(real_skipped)}
- Virtual skipped trials: {len(virtual_skipped)}

Domain-aware input:
- Base IMU feature: 2 shanks * (acc xyz + orientation matrix 3x3) = 24D
- Added domain one-hot per frame: real=[1,0], virtual=[0,1]
- Stage1 input: 26D, output: 12D ({", ".join(stage1_names)})
- Stage2 input: Stage1 pred 12D + domain-aware IMU 26D = 38D
- Stage3 input: Stage2 pred 24D + domain-aware IMU 26D = 50D

Split:
{split_description}

Mixed test metrics:
- Stage1 RMSE: {metrics1['rmse_mm']:.4f} mm, MAE: {metrics1['mae_mm']:.4f} mm
- Stage2 RMSE: {metrics2['rmse_mm']:.4f} mm, MAE: {metrics2['mae_mm']:.4f} mm, MPJPE: {metrics2['mpjpe_mm']:.4f} mm
- Stage3 Rot6D RMSE: {metrics3['rot6d_rmse']:.6f}, geodesic: {metrics3['geodesic_error_deg']:.4f} deg
- Stage4 overall RMSE: {overall4['overall_angle_rmse_deg']:.4f} deg, MAE: {overall4['overall_angle_mae_deg']:.4f} deg, PCC: {overall4['overall_angle_corr']:.4f}
"""
    (out / "experiment_summary.txt").write_text(summary, encoding="utf-8")
    print("\nDone.")
    print(summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_gravity_removed")
    parser.add_argument("--virtual_data_root", default="pelvis_relative_virtual_imu")
    parser.add_argument("--output_dir", default="real_results/mixed_real_s1s2_mocap_s3_plus_virtual_2shank_domain_aware_w120")
    parser.add_argument("--cache_dir", default="real_results/_prepared_caches")
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1_label_set", choices=["shank_foot", "knee_ankle"], default="shank_foot")
    parser.add_argument("--real_split_unit", choices=["window", "trial"], default="trial", help="Split real IMU data by window or by whole trial.")
    parser.add_argument("--virtual_split_unit", choices=["window", "trial"], default="trial", help="Split virtual IMU data by window or by whole trial.")
    parser.add_argument("--test_real_subject", default="", help="If set, all real IMU windows from this subject become the only test set.")
    parser.add_argument("--valid_ratio_remaining_real", type=float, default=0.15, help="Validation ratio for non-test real IMU windows when --test_real_subject is used.")
    parser.add_argument("--exclude_real_subjects", default="", help="Comma-separated real subjects to remove before training/evaluation.")
    parser.add_argument("--exclude_virtual_subjects", default="", help="Comma-separated virtual subjects to exclude from training.")
    parser.add_argument("--exclude_test_subject_virtual", action="store_true", help="Exclude --test_real_subject from virtual training windows.")
    parser.add_argument("--virtual_train_only", action="store_true", help="Force all remaining virtual IMU windows into the training set.")
    parser.add_argument("--no_virtual_pretrain", action="store_true", help="Use no virtual IMU windows during base pretraining; keeps real/virtual domain feature layout unchanged.")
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
