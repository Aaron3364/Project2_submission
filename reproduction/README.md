# 实验复现 Notebook 套件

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


## Self-contained checkpoint workflow

This package does not include large binary checkpoints. Run `00_pretrain_patient_holdout/pretrain_patient_holdout.ipynb` first to regenerate them from `data/`. It supports `mixed`, `real_only`, and `direct` pretraining variants and writes checkpoints to `outputs/pretrained/`. The A/B/C notebooks then load only these package-local checkpoints. For B1/B2/B3, `shared/source_trial_splits/` contains the original lightweight whole-trial split CSVs.
