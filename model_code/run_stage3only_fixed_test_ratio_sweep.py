"""Stage-3-only fine-tuning ratio sweep with fixed ratio=1.0 real-IMU test trials.

The train/validation trial assignments are copied from the original full
Stage-1--3 ratio sweep.  For each participant and seed, the ratio=1.0 test
trials are used for every ratio, so lower ratios cannot appear better merely
because difficult test trials were omitted.  Stage 1 and Stage 2 are frozen
matching subject-holdout mixed-pretraining checkpoints; only Stage 3 is updated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from evaluate_stage4_continuous_trial_fusion import angle_metrics_flat, fuse_trial_windows
from finetune_p10_from_mixed_stage1234 import instantiate_stage3, load_state
from run_mixed_real_virtual_s1s2_stage1234 import make_loaders
from run_s1s2_mocap_s3_frame_stage1234 import ROTATION_NAMES, train_model_seq
from run_single_gait_cycle_stage1234 import ANGLE_NAMES, geodesic_deg, mae, predict, rmse, rot6d_to_angles, set_seed
from run_stage3only_lr_sweep_cached import PreparedSubject, prepare_subject, write_json


SUBJECTS = ("P4", "P7", "P8", "P10", "P15")
RATIOS = (0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0)
SEEDS = (1042, 2042, 3042)


def ratio_label(ratio: float) -> str:
    return f"ratio{int(round(ratio * 100)):03d}"


def source_run_dir(
    workspace_root: Path,
    subject: str,
    ratio: float,
    seed: int,
    source_split_root: Path | None = None,
) -> Path:
    """Return a directory containing the original whole-trial split CSV.

    ``source_split_root`` makes the ratio-sweep reproducible from the packaged
    lightweight split files instead of the historical ``real_results`` tree.
    """
    if source_split_root is not None:
        return source_split_root / subject / f"{ratio_label(ratio)}_seed{seed}"
    # The original P10 ratio=1.0 / seed=1042 run predates the ratio-sweep
    # directory and is the source used by the fixed-testset evaluation.
    if subject == "P10" and np.isclose(ratio, 1.0) and seed == 1042:
        return workspace_root / "real_results" / "mixed_real_virtual_trialsplit_testP10_noP11_virtualTrainOnly_lr3e4_ep240_finetuneP10_ratio1_withP10virtual"
    return (
        workspace_root
        / "real_results"
        / f"{subject}_finetune_lr2e4_with{subject}virtual_finetune_rate_sweep"
        / f"{ratio_label(ratio)}_seed{seed}"
    )


def fixed_test_trials(fixed_table: pd.DataFrame, subject: str, seed: int) -> set[str]:
    row = fixed_table[(fixed_table["subject_id"] == subject) & (fixed_table["finetune_seed"] == seed)]
    if len(row) != 1:
        raise ValueError(f"Expected one fixed-test record for {subject}, seed={seed}; found {len(row)}")
    return {trial for trial in str(row.iloc[0]["fixed_test_trials"]).split(";") if trial}


def indices_for_run(
    prepared: PreparedSubject,
    source_split_path: Path,
    fixed_trials: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    split = pd.read_csv(source_split_path)
    needed = {"condition", "trial_id", "finetune_split"}
    if not needed.issubset(split.columns):
        raise ValueError(f"Missing columns in {source_split_path}: {sorted(needed - set(split.columns))}")
    train_keys = {
        (str(row.condition), str(row.trial_id))
        for row in split[split["finetune_split"].astype(str) == "train"].itertuples(index=False)
    }
    valid_keys = {
        (str(row.condition), str(row.trial_id))
        for row in split[split["finetune_split"].astype(str) == "valid"].itertuples(index=False)
    }
    if train_keys & valid_keys:
        raise RuntimeError(f"Overlapping train/valid trial keys in {source_split_path}")

    meta = prepared.target_index.copy().reset_index(drop=True)
    keys = list(zip(meta["condition"].astype(str), meta["trial_id"].astype(str)))
    train_idx = np.asarray([idx for idx, key in enumerate(keys) if key in train_keys], dtype=int)
    valid_idx = np.asarray([idx for idx, key in enumerate(keys) if key in valid_keys], dtype=int)
    test_idx = np.asarray([idx for idx, trial in enumerate(meta["trial_id"].astype(str)) if trial in fixed_trials], dtype=int)
    if not (set(train_idx).isdisjoint(valid_idx) and set(train_idx).isdisjoint(test_idx) and set(valid_idx).isdisjoint(test_idx)):
        overlaps = {
            "train_test": sorted(set(train_idx) & set(test_idx)),
            "valid_test": sorted(set(valid_idx) & set(test_idx)),
        }
        raise RuntimeError(f"Fixed test trial leakage for {source_split_path}: {overlaps}")
    if min(len(train_idx), len(valid_idx), len(test_idx)) == 0:
        raise RuntimeError(
            f"Invalid window split from {source_split_path}: train={len(train_idx)}, valid={len(valid_idx)}, test={len(test_idx)}"
        )

    labels = np.full((len(meta),), "unused", dtype=object)
    labels[train_idx] = "train"
    labels[valid_idx] = "valid"
    labels[test_idx] = "test"
    meta["fixed_testset_split"] = labels
    return train_idx, valid_idx, test_idx, meta


def evaluate_fixed_test(
    prepared: PreparedSubject,
    pred3: np.ndarray,
    gt3: np.ndarray,
    split_labels: np.ndarray,
    out_dir: Path,
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    target = prepared.target_data
    pred_angles = rot6d_to_angles(pred3, ROTATION_NAMES)
    gt_angles = rot6d_to_angles(gt3, ROTATION_NAMES)
    fused, trial_report = fuse_trial_windows(
        pred_angles,
        gt_angles,
        np.full((len(pred3),), "real", dtype=object),
        target["subject_id"].astype(str),
        target["trial_id"].astype(str),
        target["cycle_id"].astype(int),
        split_labels,
        weight_floor=0.08,
    )
    stage4 = out_dir / "stage4" / "continuous_trial_weighted_fusion"
    stage4.mkdir(parents=True, exist_ok=True)
    fused.to_csv(stage4 / "stage4_continuous_weighted_angle_predictions.csv", index=False)
    trial_report.to_csv(stage4 / "per_trial_metrics.csv", index=False)
    per_angle = pd.DataFrame(
        [{"angle": name, **angle_metrics_flat(fused[f"pred_{name}"], fused[f"gt_{name}"])} for name in ANGLE_NAMES]
    )
    per_angle.to_csv(stage4 / "per_angle_metrics.csv", index=False)
    macro_rmse = float(per_angle["rmse_deg"].mean())
    pooled = angle_metrics_flat(
        np.stack([fused[f"pred_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1),
        np.stack([fused[f"gt_{name}"].to_numpy(dtype=float) for name in ANGLE_NAMES], axis=-1),
    )
    write_json(
        stage4 / "test_metrics.json",
        {
            "method": "fixed ratio=1.0 real-IMU test trials; continuous Hann-weighted overlap fusion",
            "primary_metric": "arithmetic mean of six sagittal joint-angle RMSE values",
            "macro_joint_rmse_deg": macro_rmse,
            "pooled_legacy_metrics": pooled,
            "num_test_trials": int(len(trial_report)),
            "num_fused_frames": int(len(fused)),
            "angle_names": list(ANGLE_NAMES),
        },
    )
    return macro_rmse, per_angle, trial_report


def run_one(
    prepared: PreparedSubject,
    args: argparse.Namespace,
    subject: str,
    ratio: float,
    seed: int,
    fixed_trials: set[str],
    workspace_root: Path,
    output_root: Path,
    source_split_root: Path | None,
) -> dict[str, Any]:
    source_dir = source_run_dir(workspace_root, subject, ratio, seed, source_split_root)
    source_split = source_dir / f"{subject}_finetune_split_by_trial.csv"
    if not source_split.exists():
        raise FileNotFoundError(f"Source split not found: {source_split}")
    real_train_idx, valid_idx, test_idx, meta = indices_for_run(prepared, source_split, fixed_trials)
    n_real = prepared.real_pred_input_count
    virtual_idx = n_real + np.arange(prepared.virtual_train_windows)
    train_idx = np.concatenate([real_train_idx, virtual_idx])

    out_dir = output_root / "runs" / subject / f"{ratio_label(ratio)}_seed{seed}"
    stage3_dir = out_dir / "stage3"
    stage3_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    model3 = load_state(instantiate_stage3(args), prepared.pretrained_dir / "stage3" / "best_model.pt", prepared.device)
    loader_train, loader_valid = make_loaders(prepared.ft_x3, prepared.ft_y3, train_idx, valid_idx, args.batch_size)
    model3, _ = train_model_seq(
        model3,
        loader_train,
        loader_valid,
        prepared.device,
        args.seq_len,
        args.max_epochs,
        args.patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip_norm,
        stage3_dir,
        loss_extra="rot6d_geo",
    )
    torch.save(model3.state_dict(), stage3_dir / "best_model.pt")
    pred3 = predict(model3, prepared.ft_x3[:n_real], prepared.device, args.batch_size).reshape(-1, args.seq_len, 6, 6)
    gt3 = prepared.ft_y3[:n_real].reshape(-1, args.seq_len, 6, 6)
    geo_mean, geo_per = geodesic_deg(pred3[test_idx], gt3[test_idx])
    stage3_metrics = {
        "rot6d_rmse": rmse(pred3[test_idx], gt3[test_idx]),
        "rot6d_mae": mae(pred3[test_idx], gt3[test_idx]),
        "geodesic_error_deg": geo_mean,
        "per_joint_geodesic_error_deg": geo_per,
        "test_windows": int(len(test_idx)),
    }
    write_json(stage3_dir / "test_metrics.json", stage3_metrics)
    np.savez_compressed(
        stage3_dir / "stage3_predictions.npz",
        pred_rot6d=pred3,
        gt_rot6d=gt3,
        domain=np.full((len(pred3),), "real"),
        sample_id=prepared.target_data["sample_id"],
        subject_id=prepared.target_data["subject_id"],
        trial_id=prepared.target_data["trial_id"],
        cycle_id=prepared.target_data["cycle_id"],
        split=meta["fixed_testset_split"].to_numpy(),
        rotation_joint_names=np.asarray(ROTATION_NAMES),
    )
    macro_rmse, per_angle, trial_report = evaluate_fixed_test(prepared, pred3, gt3, meta["fixed_testset_split"].to_numpy(), out_dir)
    meta.to_csv(out_dir / "real_window_index_fixed_testset_split.csv", index=False)
    config = {
        "subject_id": subject,
        "finetune_rate": ratio,
        "finetune_seed": seed,
        "learning_rate": args.learning_rate,
        "stage3_only_finetune": True,
        "stage1_stage2": "matching mixed-pretrained checkpoints reused without fine-tuning",
        "pretrained_dir": str(prepared.pretrained_dir),
        "source_full_stage123_split": str(source_split),
        "fixed_test_trials": sorted(fixed_trials),
        "real_train_windows": int(len(real_train_idx)),
        "virtual_train_windows": int(prepared.virtual_train_windows),
        "valid_windows": int(len(valid_idx)),
        "fixed_test_windows": int(len(test_idx)),
        "stage4_primary_metric": "arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values",
        "stage4_macro_joint_rmse_deg": macro_rmse,
    }
    write_json(out_dir / "config_used.json", config)
    if prepared.device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "subject_id": subject,
        "finetune_rate": ratio,
        "finetune_seed": seed,
        "fixed_test_trials": ";".join(sorted(fixed_trials)),
        "macro_6angle_rmse_deg": macro_rmse,
        "stage3_geodesic_error_deg": geo_mean,
        "real_train_windows": int(len(real_train_idx)),
        "virtual_train_windows": int(prepared.virtual_train_windows),
        "valid_windows": int(len(valid_idx)),
        "fixed_test_windows": int(len(test_idx)),
        "num_test_trials": int(len(trial_report)),
        "output_dir": str(out_dir),
    }


def write_summary(root: Path, runs: pd.DataFrame, skipped: pd.DataFrame) -> None:
    runs.to_csv(root / "per_run_fixed_ratio100_testset_macro_6angle_rmse.csv", index=False)
    mean = (
        runs.groupby(["subject_id", "finetune_rate"], as_index=False)
        .agg(
            macro_6angle_rmse_mean_deg=("macro_6angle_rmse_deg", "mean"),
            macro_6angle_rmse_std_deg=("macro_6angle_rmse_deg", "std"),
            n_runs=("macro_6angle_rmse_deg", "count"),
        )
        .sort_values(["subject_id", "finetune_rate"])
    )
    mean.to_csv(root / "mean_fixed_ratio100_testset_macro_6angle_rmse.csv", index=False)
    wide = mean.pivot(index="finetune_rate", columns="subject_id", values="macro_6angle_rmse_mean_deg").reset_index()
    wide.to_csv(root / "wide_fixed_ratio100_testset_macro_6angle_rmse.csv", index=False)
    best = mean.loc[mean.groupby("subject_id")["macro_6angle_rmse_mean_deg"].idxmin()].sort_values("subject_id")
    best.to_csv(root / "best_ratio_fixed_ratio100_testset_macro_6angle_rmse.csv", index=False)
    skipped.to_csv(root / "skipped_fixed_ratio100_testset_stage3only.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    for subject, frame in mean.groupby("subject_id", sort=True):
        frame = frame.sort_values("finetune_rate")
        ax.plot(frame["finetune_rate"], frame["macro_6angle_rmse_mean_deg"], marker="o", linewidth=1.8, markersize=4.5, label=subject)
    ax.set_xlabel("Fine-tuning data ratio")
    ax.set_ylabel("Mean of six joint-angle RMSEs (deg)")
    ax.set_title("Stage 3-only fine-tuning with fixed ratio=1.0 test trials")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=5, frameon=False)
    fig.savefig(root / "P4_P7_P8_P10_P15_fixed_ratio100_testset_stage3only_macro_rmse_vs_finetune_rate.png", dpi=300)
    fig.savefig(root / "P4_P7_P8_P10_P15_fixed_ratio100_testset_stage3only_macro_rmse_vs_finetune_rate.pdf")
    plt.close(fig)

    lines = [
        "P4/P7/P8/P10/P15 fixed-test Stage 3-only fine-tuning data-ratio sweep",
        "",
        "Stage 1 and Stage 2 are frozen matching subject-holdout mixed-pretraining checkpoints.",
        "Stage 3 is initialized from the same pretrained Stage 3 checkpoint and fine-tuned only.",
        "For each subject/seed, ratio=1.0 test trials are fixed for all ratios.",
        "Primary Stage-4 metric: arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values.",
        "",
        "Best ratio by subject:",
        best.to_string(index=False),
    ]
    if not skipped.empty:
        lines.extend(["", "Skipped runs:", skipped.to_string(index=False)])
    (root / "fixed_ratio100_testset_stage3only_finetune_rate_sweep_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default=",".join(SUBJECTS))
    parser.add_argument("--ratios", default=",".join(str(v) for v in RATIOS))
    parser.add_argument("--seeds", default=",".join(str(v) for v in SEEDS))
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--output_root", default="real_results/b2_P4_P7_P8_P10_P15_stage3only_finetune_lr2e4_with_subject_virtual_finetune_rate_sweep_fixed_ratio100_testset")
    parser.add_argument(
        "--pretrained_dir_template",
        default="real_results/mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
        help="Checkpoint directory template forwarded to the Stage-3 preparation helper.",
    )
    parser.add_argument("--fixed_test_table", default="real_results/b_P4_P7_P8_P10_P15_finetune_lr2e4_with_subject_virtual_finetune_rate_sweep_fixed_ratio100_testset/fixed_ratio100_test_trials_by_subject_seed.csv")
    parser.add_argument(
        "--source_split_root",
        default="",
        help="Optional directory containing <subject>/ratioXYZ_seedN/<subject>_finetune_split_by_trial.csv files.",
    )
    parser.add_argument("--real_data_root", default="data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal")
    parser.add_argument("--virtual_data_root", default="data/pelvis_relative_virtual_imu_real_definition")
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finetune_seed", type=int, default=1042)
    parser.add_argument("--finetune_train_ratio", type=float, default=0.70)
    parser.add_argument("--finetune_valid_ratio", type=float, default=0.15)
    parser.add_argument("--valid_ratio_remaining_real", type=float, default=0.15)
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    subjects = [value for value in args.subjects.split(",") if value]
    ratios = [float(value) for value in args.ratios.split(",") if value]
    seeds = [int(value) for value in args.seeds.split(",") if value]
    if set(subjects) - set(SUBJECTS):
        raise ValueError(f"Unsupported subjects: {sorted(set(subjects) - set(SUBJECTS))}")
    package_root = Path(__file__).resolve().parents[1]
    workspace_root = package_root.parent
    if not Path(args.real_data_root).is_absolute():
        args.real_data_root = str(package_root / args.real_data_root)
    if not Path(args.virtual_data_root).is_absolute():
        args.virtual_data_root = str(package_root / args.virtual_data_root)
    root = workspace_root / args.output_root
    root.mkdir(parents=True, exist_ok=True)
    fixed_path = workspace_root / args.fixed_test_table
    fixed_table = pd.read_csv(fixed_path)
    source_split_root = Path(args.source_split_root) if args.source_split_root else None
    if source_split_root is not None and not source_split_root.is_absolute():
        source_split_root = workspace_root / source_split_root
    fixed_table.to_csv(root / "fixed_ratio100_test_trials_by_subject_seed.csv", index=False)
    write_json(
        root / "sweep_config.json",
        {
            "subjects": subjects,
            "ratios": ratios,
            "seeds": seeds,
            "learning_rate": args.learning_rate,
            "stage3_only_finetune": True,
            "stage1_stage2": "frozen matching subject-holdout mixed-pretraining checkpoints",
            "trial_split_source": "original full Stage-1--3 fine-tuning ratio sweep",
            "test_trials": "fixed ratio=1.0 test trials for the same subject and seed",
            "primary_stage4_metric": "arithmetic mean of six continuous Hann-fused sagittal joint-angle RMSE values",
        },
    )

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for subject in subjects:
        prepared = prepare_subject(args, subject, root)
        for ratio in ratios:
            for seed in seeds:
                out_dir = root / "runs" / subject / f"{ratio_label(ratio)}_seed{seed}"
                metric_path = out_dir / "stage4" / "continuous_trial_weighted_fusion" / "test_metrics.json"
                if metric_path.exists() and not args.force:
                    config = json.loads((out_dir / "config_used.json").read_text(encoding="utf-8"))
                    if config.get("finetune_rate") == ratio and config.get("finetune_seed") == seed:
                        rows.append(
                            {
                                "subject_id": subject,
                                "finetune_rate": ratio,
                                "finetune_seed": seed,
                                "fixed_test_trials": ";".join(config["fixed_test_trials"]),
                                "macro_6angle_rmse_deg": config["stage4_macro_joint_rmse_deg"],
                                "stage3_geodesic_error_deg": json.loads((out_dir / "stage3" / "test_metrics.json").read_text())["geodesic_error_deg"],
                                "real_train_windows": config["real_train_windows"],
                                "virtual_train_windows": config["virtual_train_windows"],
                                "valid_windows": config["valid_windows"],
                                "fixed_test_windows": config["fixed_test_windows"],
                                "num_test_trials": len(config["fixed_test_trials"]),
                                "output_dir": str(out_dir),
                            }
                        )
                        print(f"[resume] {subject} ratio={ratio:.1f} seed={seed}", flush=True)
                        continue
                source_split = source_run_dir(
                    workspace_root, subject, ratio, seed, source_split_root
                ) / f"{subject}_finetune_split_by_trial.csv"
                if not source_split.exists():
                    skipped.append({"subject_id": subject, "finetune_rate": ratio, "finetune_seed": seed, "reason": "source_split_missing"})
                    print(f"[skip] {subject} ratio={ratio:.1f} seed={seed}: source split missing", flush=True)
                    continue
                fixed_trials = fixed_test_trials(fixed_table, subject, seed)
                print(f"[train] {subject} ratio={ratio:.1f} seed={seed}", flush=True)
                try:
                    rows.append(
                        run_one(
                            prepared,
                            args,
                            subject,
                            ratio,
                            seed,
                            fixed_trials,
                            workspace_root,
                            root,
                            source_split_root,
                        )
                    )
                except RuntimeError as exc:
                    skipped.append({"subject_id": subject, "finetune_rate": ratio, "finetune_seed": seed, "reason": str(exc)})
                    print(f"[skip] {subject} ratio={ratio:.1f} seed={seed}: {exc}", flush=True)
        if rows:
            write_summary(root, pd.DataFrame(rows), pd.DataFrame(skipped))

    if not rows:
        raise RuntimeError("No Stage 3-only fixed-test runs completed.")
    write_summary(root, pd.DataFrame(rows), pd.DataFrame(skipped))
    print(f"Output: {root}")


if __name__ == "__main__":
    main()
