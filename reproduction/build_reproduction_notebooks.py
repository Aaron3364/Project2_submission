"""Generate the notebook-based reproduction guide for the staged IMU experiments.

This file is intentionally dependency-free: it writes Jupyter notebook JSON
with the Python standard library.  Run it from the repository root after a
fresh checkout to recreate ``Project2_Submission/reproduction`` notebooks and
their editable configuration files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from textwrap import dedent


# Keep the literal script path. ``resolve()`` can rewrite the workspace to an
# inaccessible Windows alias in the managed execution environment.
PACKAGE_ROOT = Path(__file__).parent.parent
REPRO_ROOT = PACKAGE_ROOT / "reproduction"


EXPERIMENTS = [
    {
        "folder": "00_pretrain_patient_holdout",
        "notebook": "pretrain_patient_holdout.ipynb",
        "title": "00: Build reusable subject-holdout pretrained checkpoints",
        "source_result": "Packaged reproducibility prerequisite",
        "purpose": "From the packaged real and motion-capture-derived virtual IMU data, train reusable subject-holdout checkpoints without depending on real_results.",
        "runner": "pretrain",
        "config": {
            "subjects": ["P4"],
            "pretrain_variant": "mixed",
            "checkpoint_templates": {
                "mixed": "outputs/pretrained/mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
                "real_only": "outputs/pretrained/realonly_trialsplit_test{subject}_noP11_lr3e4_ep240",
                "direct": "outputs/pretrained/direct_imu_rot6d_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
            },
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "training": {"max_epochs": 240, "patience": 35, "batch_size": 96, "learning_rate": 3e-4, "weight_decay": 1e-4, "gradient_clip_norm": 1.0},
            "stage1_label_set": "knee_ankle",
            "output_subdirectory": "outputs/reproduction/00_pretrain_patient_holdout",
        },
    },
    {
        "folder": "01_a1_learning_rate",
        "notebook": "a1_learning_rate_sweep.ipynb",
        "title": "A1: Stage 3-only fine-tuning learning-rate sweep",
        "source_result": "real_results/a5_P4_P7_P8_P10_P15_stage3only_finetune_ratio1_with_virtual_lr_sweep_cached",
        "purpose": "在固定的患者 holdout 预训练 checkpoint 上，仅微调 Stage 3，并扫描学习率。",
        "runner": "a1",
        "config": {
            "subjects": ["P4", "P7", "P8", "P10", "P15"],
            "learning_rates": [1e-5, 3e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 2.5e-4, 3e-4, 5e-4, 7.5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 1e-2],
            "pretrained_checkpoint_template": "outputs/pretrained/mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "trial_split": {"train": 0.70, "valid": 0.15, "test": 0.15, "seed": 1042},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 32, "weight_decay": 1e-4, "gradient_clip_norm": 1.0},
            "model": {"stage1_stage2": "frozen matching mixed-pretrained checkpoints", "stage3": "fine-tuned", "stage1_label_set": "knee_ankle"},
            "output_subdirectory": "outputs/reproduction/01_a1_learning_rate",
        },
    },
    {
        "folder": "02_a2_holdout_test",
        "notebook": "a2_holdout_stage3only_finetune.ipynb",
        "title": "A2: Patient-holdout Stage 3-only fine-tuning",
        "source_result": "real_results/a7_P1P17_holdout_stage3only_finetune_lr1e3_ratio1_with_subject_virtual_summary",
        "purpose": "对每位 holdout 患者使用其真实 IMU trial 与该患者 virtual IMU trial 进行 Stage 3-only 个性化微调。",
        "runner": "holdout_stage3",
        "config": {
            "subjects": ["P1", "P4", "P6", "P7", "P8", "P10", "P15", "P17"],
            "learning_rate": 1e-3,
            "pretrained_checkpoint_template": "outputs/pretrained/mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "trial_split": {"unit": "trial", "train": 0.70, "valid": 0.15, "test": 0.15, "seed": 1042},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 32, "weight_decay": 1e-4, "gradient_clip_norm": 1.0},
            "virtual_assistance": "target-subject virtual windows are appended to fine-tuning training only",
            "output_subdirectory": "outputs/reproduction/02_a2_holdout_test",
        },
    },
    {
        "folder": "03_b1_mixed_virtual_datasize",
        "notebook": "b1_mixed_virtual_datasize_sweep.ipynb",
        "title": "B1: Mixed-pretrained Stage 3-only fine-tuning data-size sweep",
        "source_result": "real_results/b3_P4_P7_P8_P10_P15_stage3only_finetune_lr1e3_with_subject_virtual_finetune_rate_sweep_fixed_ratio100_testset",
        "purpose": "在固定的真实 IMU 测试 trial 上，改变用于微调的真实 trial 比例，并将目标患者 virtual IMU 作为训练辅助。",
        "runner": "b1",
        "config": {
            "subjects": ["P4", "P7", "P8", "P10", "P15"],
            "finetune_ratios": [0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0],
            "split_seeds": [1042, 2042, 3042],
            "learning_rate": 1e-3,
            "pretrained_checkpoint_template": "outputs/pretrained/mixed_real_virtual_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
            "fixed_test_table": "reproduction/shared/fixed_ratio100_test_trials_by_subject_seed.csv",
            "source_split_root": "reproduction/shared/source_trial_splits",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 32},
            "output_subdirectory": "outputs/reproduction/03_b1_mixed_virtual_datasize",
        },
    },
    {
        "folder": "04_b2_realonly_datasize",
        "notebook": "b2_realonly_datasize_sweep.ipynb",
        "title": "B2: Real-only pretraining and fine-tuning data-size ablation",
        "source_result": "real_results/c4_realonly_pretrain_realonly_stage3only_finetune_lr1e3_datasize_sweep_fixed_ratio100_testset",
        "purpose": "使用同一固定测试 trial 表，移除 virtual IMU 预训练和微调数据，检验纯真实 IMU 的数据量趋势。",
        "runner": "b2",
        "config": {
            "subjects": ["P4", "P7", "P8", "P10", "P15"],
            "finetune_ratios": [0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0],
            "split_seeds": [1042, 2042, 3042],
            "learning_rate": 1e-3,
            "pretrained_checkpoint_template": "outputs/pretrained/realonly_trialsplit_test{subject}_noP11_lr3e4_ep240",
            "fixed_test_table": "reproduction/shared/fixed_ratio100_test_trials_by_subject_seed.csv",
            "source_split_root": "reproduction/shared/source_trial_splits",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "window": {"length": 120, "stride": 20},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 32},
            "output_subdirectory": "outputs/reproduction/04_b2_realonly_datasize",
        },
    },
    {
        "folder": "05_b3_direct_imu_rot6d_datasize",
        "notebook": "b3_direct_imu_rot6d_datasize_sweep.ipynb",
        "title": "B3: Direct IMU-to-Rot6D data-size ablation",
        "source_result": "real_results/c5_direct_imu_rot6d_stage3only_finetune_lr1e3_with_subject_virtual_datasize_sweep_fixed_ratio100_testset",
        "purpose": "跳过 Stage 1/2，直接由 domain-aware 双 shank IMU 特征预测 6D rotations，并扫描真实微调 trial 数据量。",
        "runner": "b3",
        "config": {
            "subjects": ["P4", "P7", "P8", "P10", "P15"],
            "finetune_ratios": [0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0],
            "split_seeds": [1042, 2042, 3042],
            "learning_rate": 1e-3,
            "input": "two shank IMUs: 24D plus 2D domain one-hot = 26D per frame",
            "output": "six 6D rotations = 36D per frame",
            "pretrained_checkpoint_template": "outputs/pretrained/direct_imu_rot6d_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
            "fixed_test_table": "reproduction/shared/fixed_ratio100_test_trials_by_subject_seed.csv",
            "source_split_root": "reproduction/shared/source_trial_splits",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 96},
            "output_subdirectory": "outputs/reproduction/05_b3_direct_imu_rot6d_datasize",
        },
    },
    {
        "folder": "06_c1_realonly_pretrain_ablation",
        "notebook": "c1_realonly_pretrain_stage3only_holdout.ipynb",
        "title": "C1: Real-only-pretrained Stage 3-only holdout ablation",
        "source_result": "real_results/c1_realonly_pretrain_stage3only_finetune_lr1e3_ratio1_with_subject_virtual_ablation",
        "purpose": "保持 A2 的 holdout 微调协议，但 Stage 1/2/3 初始 checkpoint 来自 real-only pretraining，用于隔离 virtual pretraining 的作用。",
        "runner": "c1",
        "config": {
            "subjects": ["P1", "P4", "P6", "P7", "P8", "P10", "P15", "P17"],
            "learning_rate": 1e-3,
            "pretrained_checkpoint_template": "outputs/pretrained/realonly_trialsplit_test{subject}_noP11_lr3e4_ep240",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "trial_split": {"unit": "trial", "train": 0.70, "valid": 0.15, "test": 0.15, "seed": 1042},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 32},
            "stage1_stage2": "frozen real-only-pretrained checkpoints",
            "virtual_assistance": "target-subject virtual windows are used in fine-tuning training only",
            "output_subdirectory": "outputs/reproduction/06_c1_realonly_pretrain_ablation",
        },
    },
    {
        "folder": "07_c3_direct_imu_rot6d_ablation",
        "notebook": "c3_direct_imu_rot6d_holdout.ipynb",
        "title": "C3: Direct IMU-to-Rot6D holdout ablation",
        "source_result": "real_results/c3_direct_imu_rot6d_holdout_finetune_lr1e3_ratio1_with_subject_virtual_summary",
        "purpose": "保持 A2 的 trial split 与 virtual IMU 辅助微调，但跳过 Stage 1/2，直接从两 shank IMUs 回归 six Rot6D outputs。",
        "runner": "c3",
        "config": {
            "subjects": ["P1", "P4", "P6", "P7", "P8", "P10", "P15", "P17"],
            "finetune_learning_rate": 1e-3,
            "pretrained_checkpoint_template": "outputs/pretrained/direct_imu_rot6d_trialsplit_test{subject}_noP11_virtualTrainOnly_lr3e4_ep240",
            "real_data_root": "data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal",
            "virtual_data_root": "data/pelvis_relative_virtual_imu_real_definition",
            "window": {"length": 120, "stride": 20},
            "trial_split": {"unit": "trial", "train": 0.70, "valid": 0.15, "test": 0.15, "seed": 1042},
            "training": {"max_epochs": 80, "patience": 15, "batch_size": 96},
            "model": {"input_dim": 26, "output_dim": 36, "domain_aware": True},
            "output_subdirectory": "outputs/reproduction/07_c3_direct_imu_rot6d_ablation",
        },
    },
]


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in dedent(source).strip().splitlines()]}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in dedent(source).strip().splitlines()]}


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


COMMON_SETUP = """
import json
import os
import subprocess
import sys
from pathlib import Path

def find_package_root() -> Path:
    override = os.environ.get("PROJECT2_PACKAGE_ROOT")
    if override:
        candidate = Path(override)
        if (candidate / "model_code").is_dir() and (candidate / "data").is_dir():
            return candidate
        raise RuntimeError(f"PROJECT2_PACKAGE_ROOT is not a Project2_Submission directory: {candidate}")
    # Do not call Path.resolve() here. On some Windows setups it rewrites the
    # workspace's displayed path (with spaces) to an inaccessible alias.
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "model_code").is_dir() and (candidate / "data").is_dir():
            return candidate
    raise RuntimeError("Run this notebook from Project2_Submission or one of its subdirectories.")

PACKAGE_ROOT = find_package_root()
WORKSPACE_ROOT = PACKAGE_ROOT.parent
MODEL_CODE = PACKAGE_ROOT / "model_code"
PYTHON = Path(sys.executable)
CONFIG_PATH = PACKAGE_ROOT / "reproduction" / EXPERIMENT_FOLDER / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

# Safety default: inspect the command first. Set True only when the data and
# matching pretrained checkpoints are present and you intend to train.
RUN_TRAINING = False
FORCE_RERUN = False
OUTPUT_ROOT = PACKAGE_ROOT / CONFIG["output_subdirectory"]
if RUN_TRAINING:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

print(f"Package root: {PACKAGE_ROOT}")
print("Tip: set PROJECT2_PACKAGE_ROOT if Python reports an inaccessible Windows path alias.")
print(f"Python: {PYTHON}")
print(f"Output root: {OUTPUT_ROOT}")
"""


PREFLIGHT = """
data_roots = [PACKAGE_ROOT / CONFIG["real_data_root"]]
if "virtual_data_root" in CONFIG:
    data_roots.append(PACKAGE_ROOT / CONFIG["virtual_data_root"])
for path in data_roots:
    print(f"{'OK' if path.is_dir() else 'MISSING'}  {path}")

template = CONFIG.get("pretrained_checkpoint_template")
if template:
    for subject in CONFIG["subjects"]:
        checkpoint_dir = PACKAGE_ROOT / template.format(subject=subject)
        print(f"{'OK' if checkpoint_dir.is_dir() else 'EXTERNAL/MISSING'}  {checkpoint_dir}")
"""


def command_cell(spec: dict) -> str:
    runner = spec["runner"]
    if runner == "pretrain":
        return """
# Choose one variant at a time.  Re-run this cell with another variant when
# the downstream ablation needs a different checkpoint family.
PRETRAIN_VARIANT = CONFIG["pretrain_variant"]  # mixed | real_only | direct
if PRETRAIN_VARIANT not in CONFIG["checkpoint_templates"]:
    raise ValueError(f"Unknown pretraining variant: {PRETRAIN_VARIANT}")

def pretrain_command(subject: str) -> list[str]:
    checkpoint_dir = PACKAGE_ROOT / CONFIG["checkpoint_templates"][PRETRAIN_VARIANT].format(subject=subject)
    common = [
        "--real_data_root", str(PACKAGE_ROOT / CONFIG["real_data_root"]),
        "--virtual_data_root", str(PACKAGE_ROOT / CONFIG["virtual_data_root"]),
        "--seq_len", str(CONFIG["window"]["length"]),
        "--stride", str(CONFIG["window"]["stride"]),
        "--seed", "42",
        "--exclude_real_subjects", "P11",
        "--exclude_virtual_subjects", "P11",
        "--batch_size", str(CONFIG["training"]["batch_size"]),
        "--weight_decay", str(CONFIG["training"]["weight_decay"]),
        "--gradient_clip_norm", str(CONFIG["training"]["gradient_clip_norm"]),
    ]
    if PRETRAIN_VARIANT == "direct":
        return [
            str(PYTHON), str(MODEL_CODE / "run_direct_imu_rot6d_holdout_finetune.py"),
            "--project_root", str(PACKAGE_ROOT),
            "--pretrain_output_dir", str(checkpoint_dir),
            "--finetune_output_dir", str(checkpoint_dir / "_fine_tuning_not_run"),
            "--pretrain_only",
            "--subject_id", subject,
            *common,
            "--real_split_unit", "trial", "--virtual_split_unit", "trial",
            "--stage1_label_set", CONFIG["stage1_label_set"],
            "--pretrain_learning_rate", str(CONFIG["training"]["learning_rate"]),
            "--pretrain_max_epochs", str(CONFIG["training"]["max_epochs"]),
            "--pretrain_patience", str(CONFIG["training"]["patience"]),
        ]
    command = [
        str(PYTHON), str(MODEL_CODE / "run_mixed_real_virtual_s1s2_stage1234.py"),
        "--output_dir", str(checkpoint_dir),
        "--cache_dir", str(PACKAGE_ROOT / "outputs" / "prepared_caches" / f"{PRETRAIN_VARIANT}_{subject}"),
        "--test_real_subject", subject,
        "--exclude_test_subject_virtual", "--virtual_train_only",
        "--real_split_unit", "trial", "--virtual_split_unit", "trial",
        "--stage1_label_set", CONFIG["stage1_label_set"],
        "--learning_rate", str(CONFIG["training"]["learning_rate"]),
        "--max_epochs", str(CONFIG["training"]["max_epochs"]),
        "--patience", str(CONFIG["training"]["patience"]),
        *common,
    ]
    if PRETRAIN_VARIANT == "real_only":
        command.append("--no_virtual_pretrain")
    return command

for subject in CONFIG["subjects"]:
    command = pretrain_command(subject)
    print("\\n" + " ".join(command))
    if RUN_TRAINING:
        subprocess.run(command, check=True)
"""
    if runner == "a1":
        return """
command = [
    str(PYTHON), str(MODEL_CODE / "run_stage3only_lr_sweep_cached.py"),
    "--subjects", ",".join(CONFIG["subjects"]),
    "--learning_rates", ",".join(map(str, CONFIG["learning_rates"])),
    "--output_root", str(OUTPUT_ROOT),
    "--pretrained_dir_template", str(PACKAGE_ROOT / CONFIG["pretrained_checkpoint_template"]),
    "--real_data_root", str(PACKAGE_ROOT / CONFIG["real_data_root"]),
    "--virtual_data_root", str(PACKAGE_ROOT / CONFIG["virtual_data_root"]),
    "--seq_len", str(CONFIG["window"]["length"]),
    "--stride", str(CONFIG["window"]["stride"]),
    "--max_epochs", str(CONFIG["training"]["max_epochs"]),
    "--patience", str(CONFIG["training"]["patience"]),
    "--batch_size", str(CONFIG["training"]["batch_size"]),
]
if FORCE_RERUN:
    command.append("--force")
print(" ".join(command))
if RUN_TRAINING:
    subprocess.run(command, check=True)
"""
    if runner in {"b1", "b2", "b3"}:
        script = {"b1": "run_stage3only_fixed_test_ratio_sweep.py", "b2": "run_realonly_stage3only_fixed_test_ratio_sweep.py", "b3": "run_direct_imu_rot6d_fixed_test_ratio_sweep.py"}[runner]
        virtual = "\n    \"--virtual_data_root\", str(PACKAGE_ROOT / CONFIG[\"virtual_data_root\"])," if runner in {"b1", "b3"} else ""
        return f"""
FIXED_TEST_TABLE = PACKAGE_ROOT / CONFIG["fixed_test_table"]
command = [
    str(PYTHON), str(MODEL_CODE / "{script}"),
    "--subjects", ",".join(CONFIG["subjects"]),
    "--ratios", ",".join(map(str, CONFIG["finetune_ratios"])),
    "--seeds", ",".join(map(str, CONFIG["split_seeds"])),
    "--learning_rate", str(CONFIG["learning_rate"]),
    "--output_root", str(OUTPUT_ROOT),
    "--pretrained_dir_template", str(PACKAGE_ROOT / CONFIG["pretrained_checkpoint_template"]),
    "--fixed_test_table", str(FIXED_TEST_TABLE),
    "--source_split_root", str(PACKAGE_ROOT / CONFIG["source_split_root"]),
    "--real_data_root", str(PACKAGE_ROOT / CONFIG["real_data_root"]),{virtual}
    "--seq_len", str(CONFIG["window"]["length"]),
    "--stride", str(CONFIG["window"]["stride"]),
    "--max_epochs", str(CONFIG["training"]["max_epochs"]),
    "--patience", str(CONFIG["training"]["patience"]),
    "--batch_size", str(CONFIG["training"]["batch_size"]),
]
if FORCE_RERUN:
    command.append("--force")
print(" ".join(command))
if RUN_TRAINING:
    subprocess.run(command, check=True)
"""
    if runner in {"holdout_stage3", "c1"}:
        return """
def stage3_only_command(subject: str) -> list[str]:
    checkpoint = PACKAGE_ROOT / CONFIG["pretrained_checkpoint_template"].format(subject=subject)
    return [
        str(PYTHON), str(MODEL_CODE / "finetune_p10_from_mixed_stage1234.py"),
        "--project_root", str(PACKAGE_ROOT),
        "--pretrained_dir", str(checkpoint),
        "--output_dir", str(OUTPUT_ROOT / subject),
        "--subject_id", subject,
        "--p10_finetune_ratio", "1.0",
        "--finetune_seed", str(CONFIG["trial_split"]["seed"]),
        "--finetune_train_ratio", str(CONFIG["trial_split"]["train"]),
        "--finetune_valid_ratio", str(CONFIG["trial_split"]["valid"]),
        "--real_split_unit", "trial", "--virtual_split_unit", "trial",
        "--stage1_label_set", "knee_ankle",
        "--exclude_real_subjects", "P11", "--exclude_virtual_subjects", "P11",
        "--exclude_test_subject_virtual", "--include_subject_virtual_in_finetune",
        "--stage3_only_finetune",
        "--learning_rate", str(CONFIG["learning_rate"]),
        "--max_epochs", str(CONFIG["training"]["max_epochs"]),
        "--patience", str(CONFIG["training"]["patience"]),
        "--batch_size", str(CONFIG["training"]["batch_size"]),
    ]

for subject in CONFIG["subjects"]:
    command = stage3_only_command(subject)
    print("\\n" + " ".join(command))
    if RUN_TRAINING:
        subprocess.run(command, check=True)
        subprocess.run([str(PYTHON), str(MODEL_CODE / "evaluate_stage4_continuous_trial_fusion.py"), "--result_dir", str(OUTPUT_ROOT / subject)], check=True)
"""
    if runner == "c3":
        return """
def direct_command(subject: str) -> list[str]:
    checkpoint = PACKAGE_ROOT / CONFIG["pretrained_checkpoint_template"].format(subject=subject)
    return [
        str(PYTHON), str(MODEL_CODE / "run_direct_imu_rot6d_holdout_finetune.py"),
        "--project_root", str(PACKAGE_ROOT),
        "--pretrain_output_dir", str(OUTPUT_ROOT / subject / "pretrain_reference"),
        "--finetune_output_dir", str(OUTPUT_ROOT / subject),
        "--reuse_pretrained_dir", str(checkpoint),
        "--subject_id", subject,
        "--real_data_root", str(PACKAGE_ROOT / CONFIG["real_data_root"]),
        "--virtual_data_root", str(PACKAGE_ROOT / CONFIG["virtual_data_root"]),
        "--finetune_learning_rate", str(CONFIG["finetune_learning_rate"]),
        "--finetune_ratio", "1.0",
        "--finetune_seed", str(CONFIG["trial_split"]["seed"]),
        "--finetune_train_ratio", str(CONFIG["trial_split"]["train"]),
        "--finetune_valid_ratio", str(CONFIG["trial_split"]["valid"]),
        "--real_split_unit", "trial", "--virtual_split_unit", "trial",
        "--exclude_real_subjects", "P11", "--exclude_virtual_subjects", "P11",
        "--finetune_max_epochs", str(CONFIG["training"]["max_epochs"]),
        "--finetune_patience", str(CONFIG["training"]["patience"]),
        "--batch_size", str(CONFIG["training"]["batch_size"]),
    ]

for subject in CONFIG["subjects"]:
    command = direct_command(subject)
    print("\\n" + " ".join(command))
    if RUN_TRAINING:
        subprocess.run(command, check=True)
        subprocess.run([str(PYTHON), str(MODEL_CODE / "evaluate_stage4_continuous_trial_fusion.py"), "--result_dir", str(OUTPUT_ROOT / subject)], check=True)
"""
    raise ValueError(f"Unknown runner: {runner}")


def result_cell(spec: dict) -> str:
    return """
import pandas as pd

csv_candidates = list(OUTPUT_ROOT.rglob("*macro*rmse*.csv")) + list(OUTPUT_ROOT.rglob("*summary*.csv"))
if not csv_candidates:
    print("尚未找到结果 CSV。先将 RUN_TRAINING 改为 True 并运行训练单元。")
else:
    for path in sorted(set(csv_candidates))[:8]:
        print(f"\\n--- {path.relative_to(OUTPUT_ROOT)} ---")
        try:
            print(pd.read_csv(path).head(10).to_string(index=False))
        except Exception as error:
            print(error)
"""


def make_experiment_notebook(spec: dict) -> dict:
    folder = spec["folder"]
    cells = [
        markdown(f"""
        # {spec['title']}

        **原始结果目录：** `{spec['source_result']}`

        **目的：** {spec['purpose']}

        本 notebook 按“配置路径 → 检查依赖 → 生成/执行训练命令 → 汇总结果”的顺序组织。
        真实和虚拟数据均不在本 notebook 内复制；路径与超参数统一在同目录 `config.json` 中维护。
        """),
        code(f"EXPERIMENT_FOLDER = {folder!r}\n" + COMMON_SETUP),
        markdown("""
        ## 1. 配置检查

        请先检查 `config.json`。`pretrained_checkpoint_template` 指向原项目生成的 checkpoint；这些大文件不随本轻量复现代码打包，需要自行提供或先运行相应预训练实验。
        """),
        code("print(json.dumps(CONFIG, indent=2, ensure_ascii=False))\n" + PREFLIGHT),
        markdown("""
        ## 2. 训练调用

        默认 `RUN_TRAINING=False`，本单元只打印可复现命令。确认路径、CUDA 环境和输出目录后，将其设为 `True` 再运行。
        """),
        code(command_cell(spec)),
        markdown("""
        ## 3. 结果读取

        Stage 4 的主指标为连续 trial 重建后，六个矢状面关节角 RMSE 的算术平均。下方只读取本 notebook 生成的输出目录，不修改原始实验结果。
        """),
        code(result_cell(spec)),
    ]
    return notebook(cells)


def write_readme() -> None:
    text = """# 实验复现 Notebook 套件

本目录按照 `writing/experiment_code.md` 的主流程顺序整理：A1 学习率选择、A2 患者 holdout 测试、B1 mixed+virtual 数据量扫描、B2 纯真实 IMU 数据量消融、B3 直接 IMU-to-Rot6D 数据量消融。C1 与 C3 为对应的 holdout 消融实验，排在主流程之后。

## 使用方式

1. 在 `Project2_Submission` 根目录创建并激活 Python 环境，安装 `requirements.txt` 中依赖。
2. 确认 `data/` 下存在真实 IMU、virtual IMU 和标签数据。
3. 提供每个 `config.json` 所指向的预训练 checkpoint。checkpoint 未随本整理包复制，以避免提交大体积模型文件。
4. 打开对应 notebook；先运行配置检查单元，再将 `RUN_TRAINING=True`。
5. 每个实验默认写入 `Project2_Submission/outputs/reproduction/<实验编号>/`，不会覆盖 `real_results/` 的已完成结果。

在部分 Windows 环境中，Python 可能将工作区路径映射为不可写别名。此时先设置 `PROJECT2_PACKAGE_ROOT` 为实际的 `Project2_Submission` 目录，再打开 notebook。

## 共同规则

- 所有微调均先按**完整 trial** 划分训练/验证/测试集，之后才生成长度为 120、stride 为 20 的滑动窗口。
- Stage 4 使用重叠窗口的 center-weighted Hann fusion 重建连续 trial，并以六个矢状面 hip/knee/ankle 的 RMSE 算术平均作为主指标。
- P11 依照原实验设计排除。
- B1、B2、B3 使用相同的 ratio=1.0 固定真实 IMU 测试 trial 表，确保不同 data-size 的误差可直接比较。

## 目录

| 目录 | 对应原始实验 | 调用的核心脚本 |
|---|---|---|
| `01_a1_learning_rate` | A1 / `a5_...` | `run_stage3only_lr_sweep_cached.py` |
| `02_a2_holdout_test` | A2 / `a7_...` | `finetune_p10_from_mixed_stage1234.py` |
| `03_b1_mixed_virtual_datasize` | B1 / `b3_...` | `run_stage3only_fixed_test_ratio_sweep.py` |
| `04_b2_realonly_datasize` | B2 / `c4_...` | `run_realonly_stage3only_fixed_test_ratio_sweep.py` |
| `05_b3_direct_imu_rot6d_datasize` | B3 / `c5_...` | `run_direct_imu_rot6d_fixed_test_ratio_sweep.py` |
| `06_c1_realonly_pretrain_ablation` | C1 / `c1_...` | `finetune_p10_from_mixed_stage1234.py` |
| `07_c3_direct_imu_rot6d_ablation` | C3 / `c3_...` | `run_direct_imu_rot6d_holdout_finetune.py` |

`shared/fixed_ratio100_test_trials_by_subject_seed.csv` 是从 B1 原始结果复制的固定测试 trial 配置，不是训练数据。
"""
    (REPRO_ROOT / "README.md").write_text(text, encoding="utf-8")
    # The package now includes data and code needed to regenerate checkpoints.
    # Keep this short addendum in ASCII so it remains readable in terminals
    # whose legacy code pages cannot display the Chinese guide above.
    with (REPRO_ROOT / "README.md").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\n## Self-contained checkpoint workflow\n\n"
            "This package does not include large binary checkpoints. Run "
            "`00_pretrain_patient_holdout/pretrain_patient_holdout.ipynb` first to regenerate them from `data/`. "
            "It supports `mixed`, `real_only`, and `direct` pretraining variants and writes checkpoints to `outputs/pretrained/`. "
            "The A/B/C notebooks then load only these package-local checkpoints. "
            "For B1/B2/B3, `shared/source_trial_splits/` contains the original lightweight whole-trial split CSVs.\n"
        )


def write_shared_readme() -> None:
    shared = REPRO_ROOT / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "README.md").write_text(
        """# 共享复现实验配置

`fixed_ratio100_test_trials_by_subject_seed.csv` 从原始 B1 结果目录复制。
它记录 P4、P7、P8、P10、P15 在三个随机 seed 下、finetune ratio=1.0 时的真实 IMU 测试 trial。

B1、B2、B3 使用同一份表，使 data-size 改变时的最终真实 IMU 测试 trial 保持一致。该文件不包含 IMU、Mocap 或标签数据。
""",
        encoding="utf-8",
    )


def main() -> None:
    REPRO_ROOT.mkdir(parents=True, exist_ok=True)
    write_readme()
    write_shared_readme()
    for spec in EXPERIMENTS:
        directory = REPRO_ROOT / spec["folder"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(spec["config"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (directory / spec["notebook"]).write_text(json.dumps(make_experiment_notebook(spec), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (REPRO_ROOT / "experiment_registry.json").write_text(
        json.dumps([{key: spec[key] for key in ("folder", "notebook", "title", "source_result", "runner")} for spec in EXPERIMENTS], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(EXPERIMENTS)} notebooks under {REPRO_ROOT}")


if __name__ == "__main__":
    main()
