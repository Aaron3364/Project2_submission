# Project2 Submission

## GitHub 完整复现

本包已包含模型代码、处理后的 real/virtual IMU 数据和 Stage 1--3 标签。为避免提交大体积二进制文件，预训练 checkpoint 不随仓库发布，但可完全由包内数据重新生成，不依赖 `real_results/` 或本机绝对路径。

推荐顺序如下：

1. 在 `Project2_Submission/` 中按 `requirements.txt` 或 `environment.yml` 建立环境。
2. 运行 `python reproduction/smoke_test.py`。该测试会在 `outputs/smoke_test/` 中完成一次 1-epoch 的 mixed 预训练、Stage 3-only 微调和连续 Stage 4 评估。
3. 打开 `reproduction/00_pretrain_patient_holdout/pretrain_patient_holdout.ipynb`，设置 `RUN_TRAINING=True`，选择 `mixed`、`real_only` 或 `direct`，为所需 holdout 患者生成 checkpoint。
4. 再运行 A1/A2/B1/B2/B3/C1/C3 对应 notebook。它们只读取 `outputs/pretrained/` 下由第 3 步生成的包内 checkpoint。

已执行的验证记录见 [reproduction/SMOKE_TEST.md](reproduction/SMOKE_TEST.md)。

所有 split 均先按完整 trial 划分、再切成长度 120、stride 20 的窗口。B1/B2/B3 所用的历史 whole-trial split CSV 位于 `reproduction/shared/source_trial_splits/`；其 `manifest.json` 记录了历史上未生成的条件，脚本会跳过这些条件而不会伪造划分。

> 新增的 A1/A2/B1/B2/B3/C1/C3 复现实验 notebook、配置和运行说明见 [reproduction/README.md](reproduction/README.md)。

## 实验名称

`mixed_real_no_extra_gravity_plus_virtual_realdef_2shank_domain_aware_stage1_knee_ankle_w120_tuned_lr3e4_ep240`

## 实验目的

本实验用于评估真实 IMU 与虚拟 IMU 混合训练在下肢运动学重建任务中的效果。

主要目标包括：

- 使用真实 IMU 与 virtual IMU 共同训练模型。
- 研究仅使用两个 shank IMU 时的下肢运动学重建能力。
- 使用 domain-aware 策略区分 real IMU 与 virtual IMU，减小二者之间的 domain gap。
- 通过 Stage1-Stage4 pipeline 预测下肢关节角度。
- 重点关注 Stage 1 中 knee / ankle 相关位置特征，以及最终 HIP / KNEE / ANKLE 角度预测效果。

## 文件夹结构

```text
Project2_Submission/
|-- ENVIRONMENT.md
|-- data_split/
|   `-- split_config.json
|-- environment.yml
|-- scripts/
|   |-- train_real_only.py
|   |-- train_mixed.py
|   |-- evaluate_stage1234.py
|   `-- plot_joint_angle_curves.py
|-- model_code/
|   |-- model_stage1.py
|   |-- model_stage2.py
|   |-- model_stage3.py
|   |-- run_mixed_real_virtual_s1s2_stage1234.py
|   |-- run_s1s2_mocap_s3_frame_stage1234.py
|   |-- run_single_gait_cycle_stage1234.py
|   `-- ...
|-- source_outputs/
|   |-- stage1/
|   |-- stage2/
|   |-- stage3/
|   |-- stage4/
|   `-- stage4_frontal_xz/
|-- results/
|   |-- stage_summary.csv
|   |-- per_joint_metrics.csv
|   |-- per_subject_metrics.csv
|   `-- per_trial_metrics.csv
|-- figures/
|-- requirements.txt
`-- README.md
```

## 文件说明

- `data_split/split_config.json`：记录实验名称、数据来源说明、预处理信息、窗口切片规则、训练/验证/测试划分、模型输入输出维度，以及当前缺失的信息。
- `ENVIRONMENT.md`：环境配置说明，包括依赖安装、CUDA 检查和脚本快速测试命令。
- `environment.yml`：conda 环境配置文件。
- `requirements.txt`：pip 依赖列表。
- `scripts/train_real_only.py`：real-only baseline 的运行入口。使用 `--run_training` 可调用 `model_code/` 中的完整 real-only Stage1-Stage4 pipeline；使用 `--reproduce_results` 可重新生成已打包结果表和图。
- `scripts/train_mixed.py`：mixed training 的运行入口。使用 `--run_training` 可调用 `model_code/` 中的完整 mixed real + virtual IMU pipeline；使用 `--reproduce_results` 可以从 `source_outputs/` 重新生成结果表格和图。
- `scripts/evaluate_stage1234.py`：读取 `source_outputs/`，重新生成标准化的结果 CSV。
- `scripts/plot_joint_angle_curves.py`：读取 `source_outputs/` 中的预测结果 CSV，绘制 ground truth 与 prediction 的关节角度曲线。
- `model_code/`：完整模型与训练/评估代码，包括 Stage 1、Stage 2、Stage 3 网络结构，Rot6D 工具，真实/混合 IMU 的 Stage1-Stage4 训练 pipeline，以及 Stage 4 角度评估代码。
- `source_outputs/`：为了让本文件夹独立复现实验结果而复制进来的最小源输出文件，包括各 stage 指标和 Stage 4 预测曲线数据。
- `results/stage_summary.csv`：Stage1-Stage4 的总体指标汇总。
- `results/per_joint_metrics.csv`：Stage 3 每个 rotation joint 的 geodesic error，以及 Stage 4 每个角度的误差指标。
- `results/per_subject_metrics.csv`：按 subject 汇总的 Stage 4 指标。
- `results/per_trial_metrics.csv`：按 trial 汇总的 Stage 4 指标。
- `figures/`：只包含与目标实验直接相关的可视化结果。

## 数据预处理

### 输入数据

- 真实 IMU 数据来源：`data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal`，当前提交包内已包含该目录。
- 虚拟 IMU 数据来源：`data/pelvis_relative_virtual_imu_real_definition`，当前提交包内已包含该目录。
- Stage 1 位置标签：`data/all_subject_pelvis_relative_coordinates`，当前提交包内已包含该目录。
- Stage 2 joint position 标签：`data/all_subject_all_lower_joint_gt`，当前提交包内已包含该目录。
- Stage 3 Rot6D 标签：`data/all_subject_lower_limb_rotation_6d`，当前提交包内已包含该目录。
- 患侧/健康侧信息：`data/Paretic_Info.csv`，当前提交包内已包含该文件。
- 真实 IMU 对齐源 CSV：`outputs/extracted_walk_imu/S1_S2_filtered_peak200_w2peak20_aligned_rotation6d`，当前提交包内只包含训练所需的 aligned source CSV，用于恢复真实 IMU 样本对应的 Mocap frame index。
- 使用的数据类型：real IMU + virtual IMU。
- IMU 传感器设置：2 个 shank IMU，其中 S1 = left shank，S2 = right shank。
- 每帧基础 IMU 特征：`2 x (3D acceleration + 3x3 orientation matrix) = 24D`。
- Domain-aware 特征：每帧额外拼接 real / virtual one-hot，因此 Stage 1 输入为 26D。

### 坐标系与重力处理

- 真实 IMU 目标坐标系：`mocap_pelvis_S3_frame`。
- 真实 IMU 坐标转换定义：`v_S3 = R_pelvis_shank @ R_body_sensor @ v_sensor`。
- 真实 IMU 重力处理：跳过额外去重力步骤；当前处理认为输入源已经完成重力补偿，因此 `linear_acc_in_S3_mocap = acc_in_S3_mocap`。
- 是否额外加入 gravity：`false`。
- 虚拟 IMU 是否采用 real definition：`true`。
- 虚拟 IMU 特征排列：`S1_linear_acc_in_S3_mocap_xyz, R_pelvis_left_shank_3x3, S2_linear_acc_in_S3_mocap_xyz, R_pelvis_right_shank_3x3`。
- 虚拟 IMU 重力处理：原始 virtual IMU 中不包含额外 gravity term，因此不再做 subtraction。

### 窗口切片

- Window length = 120 frames。
- Sliding-window stride = 20 frames。
- 含义：每个训练样本是一个 trial 中连续 120 帧的时间窗口。
- 切片规则：对于长度为 `n` 的 trial，窗口起点为 `0, stride, 2*stride, ...`，只保留满足 `start + window_length <= n` 的窗口。

### 时间对齐

- 真实 IMU 对齐来源目录：`outputs\extracted_walk_imu\S1_S2_filtered_peak200_w2peak20_aligned_rotation6d`。
- 真实 IMU 与 Mocap label 的对齐方式：真实 S1/S2 IMU trial 已经是提取并对齐后的 walking segment。处理后的 NPZ 文件中，IMU 特征和 mocap-derived label 在生成 sliding window 前共享同一个 frame index。
- 虚拟 IMU 与 Mocap label 的对齐方式：虚拟 IMU 按 subject / condition / trial 生成，并通过相同 trial id 与 mocap label 文件匹配；窗口切片前按帧读取同一 trial 的 label。
- 精确 temporal offset / lag：当前打包文件中没有记录。
- 单一全局 sampling rate：当前打包文件中没有记录。

### 数据划分

- 当前默认 Split mode：`patient_internal_random_70_15_15_by_trial`。
- 当前默认 Split unit：`trial`。
- 每个真实 IMU trial 会完整归属到 train / validation / test 中的一个集合，不再把同一 trial 的不同 window 随机分到多个集合。
- Random seed：42。
- Train：real train windows + all virtual windows。
- Validation：仅使用 real validation windows。
- Test：仅使用 real test windows。
- 原始打包结果曾使用 window-level split：real train / validation / test windows = 1201 / 255 / 267。
  - 补齐 Stage1/Stage2/Stage3 标签和 aligned source CSV 后，可用 real windows 增加到 1811。历史 window-level smoke test 中 train / validation / test windows 为 5363 / 267 / 282。
- 改为 trial-level split 后，1 epoch smoke test 中 real train / validation / test windows 为 1158 / 190 / 463，对应 real train / validation / test trials 为 45 / 8 / 16；加上 4101 个 virtual train windows 后，总 train windows 为 5259。
- Trial-level split 详细报告见 `data_split/trial_split_experiment_report.txt`。
- Trial-level split 的 subject/window 汇总见 `data_split/trial_split_real_windows_by_subject.csv`。
- Trial-level split 的 trial 清单见 `data_split/trial_split_real_trials.csv`。

### 当前提交包内的数据规模

- `data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal/`：113 个文件，约 10.61 MB。
- `data/pelvis_relative_virtual_imu_real_definition/`：292 个文件，约 42.61 MB。
- `data/all_subject_pelvis_relative_coordinates/`：148 个文件，约 14.08 MB。
- `data/all_subject_all_lower_joint_gt/`：149 个文件，约 27.23 MB。
- `data/all_subject_lower_limb_rotation_6d/`：146 个文件，约 65.60 MB。
- `data/Paretic_Info.csv`：患侧/健康侧标记文件。
- `outputs/extracted_walk_imu/S1_S2_filtered_peak200_w2peak20_aligned_rotation6d/`：69 个 aligned source CSV，约 25.84 MB，用于真实 IMU 与 Mocap label 的 frame index 对齐。
- 这些目录是运行 `--run_training` 所需的处理后 compact 数据和标签。更上游的原始 IMU / Mocap 大文件没有包含在本提交包内。
- 标签完整性检查见 `data_split/label_completeness_report.txt`。

## 训练脚本

本提交包现在包含完整模型代码，位于 `model_code/`。其中：

- `model_stage1.py`：Stage 1 TCN-BiGRU-Attention 模型。
- `model_stage2.py`：Stage 2 Residual BiGRU-Attention 模型。
- `model_stage3.py`：Stage 3 TCN-BiGRU + Rot6D head 模型。
- `rotation_utils.py`：Rot6D 到 rotation matrix 的转换，以及 geodesic loss / error。
- `run_mixed_real_virtual_s1s2_stage1234.py`：本 mixed real + virtual IMU 实验对应的完整 Stage1-Stage4 训练流程。
- `run_s1s2_mocap_s3_frame_stage1234.py`：real-only baseline 的完整 Stage1-Stage4 训练流程。
- `run_single_gait_cycle_stage1234.py`：共享 dataset、scaler、training loop、prediction、metrics 和 Stage 4 angle conversion 工具。

需要注意：本提交包已经包含完整模型代码，以及重新训练所需的 compact processed IMU 数据和标签。为避免 GitHub 仓库过大，未包含更上游的原始 IMU/Mocap 大体积文件；它们仅在重新执行最早的数据切片或坐标变换步骤时需要。

若要在本文件夹内完整训练，请按如下结构放置数据：

```text
Project2_Submission/data/
|-- processed_s1s2_mocap_s3_frame_no_extra_gravity_removal/
|-- pelvis_relative_virtual_imu_real_definition/
|-- all_subject_pelvis_relative_coordinates/
|-- all_subject_all_lower_joint_gt/
|-- all_subject_lower_limb_rotation_6d/
`-- Paretic_Info.csv

Project2_Submission/outputs/
`-- extracted_walk_imu/S1_S2_filtered_peak200_w2peak20_aligned_rotation6d/
```

当前提交包已经包含上述数据目录和标签文件，因此可以直接进行 smoke training 或完整训练。

### `train_real_only.py`

功能：记录 real-IMU-only baseline 的训练设置与 Stage1-Stage4 接口。

- 输入数据：来自 `data/processed_s1s2_mocap_s3_frame_no_extra_gravity_removal` 的真实 S1/S2 shank IMU 特征。
- Stage 1 label：L/R knee 与 L/R ankle 的 pelvis-frame position，每帧 12D。
- Stage 2 label：all lower-limb joint positions，每帧 24D。
- Stage 3 label：6 个 lower-limb 6D rotations，每帧 36D。
- Stage 4：将 Stage 3 的 6D rotation 转换为 HIP / KNEE / ANKLE 关节角度。
- 主要超参数：window length 120，stride 20，learning rate 3e-4，max epochs 240，batch size 96。

示例：

```bash
python scripts/train_real_only.py --dry_run
python scripts/train_real_only.py
python scripts/train_real_only.py --run_training
```

### `train_mixed.py`

功能：记录并复现本 mixed real + virtual IMU 实验的配置。

- 输入数据：real S1/S2 IMU + real-definition 格式的 virtual S1/S2 IMU。
- Domain-aware 输入：每帧拼接 one-hot，real=[1,0]，virtual=[0,1]。
- Stage 1 label set：knee_ankle。
- Stage 1：`[120,26] -> [120,12]`。
- Stage 2：`[120,38] -> [120,24]`。
- Stage 3：`[120,50] -> [120,36]`。
- 主要超参数：window length 120，stride 20，learning rate 3e-4，max epochs 240，patience 35，batch size 96。

示例：

```bash
python scripts/train_mixed.py --dry_run
python scripts/train_mixed.py
python scripts/train_mixed.py --run_training
```

注意：本提交包中的训练脚本使用顶部 `CONFIG` 字典和 package-relative path。`--run_training` 会调用 `model_code/` 中的完整训练代码；如果没有提供上面所列的数据目录，训练会因为缺少数据而停止。

当前 `train_mixed.py` 默认使用 trial-level split。若需要显式指定：

```bash
python scripts/train_mixed.py --run_training --real_split_unit trial
```

快速 smoke test 可以只跑 1 个 epoch：

```bash
python scripts/train_mixed.py --run_training --real_split_unit trial --rebuild_cache --max_epochs 1 --batch_size 96 --output_dir training_smoke/mixed_trialsplit_smoke --cpu
```

在当前 Windows / Anaconda 环境中，PyTorch 与 NumPy 可能触发 Intel OpenMP 重复加载错误。如果出现 `OMP: Error #15`，可临时设置：

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python scripts/train_mixed.py --run_training --real_split_unit trial --rebuild_cache --max_epochs 1 --batch_size 96 --output_dir training_smoke/mixed_trialsplit_smoke --cpu
```

该设置适合用于 smoke test；正式训练时更推荐整理环境中的 OpenMP / MKL 依赖，避免重复加载。

若要从已打包的 `source_outputs/` 重新生成结果表格和图：

```bash
python scripts/train_mixed.py --reproduce_results
```

## 评估

`evaluate_stage1234.py` 会读取本包内的 `source_outputs/`，并重新生成标准化 CSV 到 `Project2_Submission/results/`。

它加载已有的 metrics / prediction outputs，而不是重新训练模型：

- Stage 1 metrics：`stage1/test_metrics_real_only.json`。
- Stage 2 metrics：`stage2/test_metrics_real_only.json`。
- Stage 3 metrics：`stage3/test_metrics_real_only.json`。
- Stage 4 continuous weighted metrics：`stage4/continuous_trial_weighted_fusion/`。

示例：

```bash
python scripts/evaluate_stage1234.py
```

输出文件：

- `stage_summary.csv`：Stage1-Stage4 总体指标。
- `per_joint_metrics.csv`：按 joint / angle 统计的 rotation 和 angle 指标。
- `per_subject_metrics.csv`：按 subject 汇总的 Stage 4 指标。
- `per_trial_metrics.csv`：按 trial 汇总的 Stage 4 指标。

指标包括原始实验中已有的 RMSE、MAE、Pearson correlation 和 R2。nRMSE 当前不可用，因为原实验输出中没有保存 normalization denominator。

## 图表

`figures/` 中只包含从目标实验复制或由目标实验直接生成的图：

- `stage4_mean_angle_trajectory.png`：Stage 4 平均角度轨迹。
- `stage1234_angle_comparison.png`：提交友好命名的 Stage 4 角度轨迹图。
- `stage4_angle_trajectories_by_trial/*.png`：每个 trial 的 HIP / KNEE / ANKLE 角度曲线，包含 ground truth 和 prediction。

目标实验文件夹中没有单独的 Stage 1、Stage 2、Stage 3 performance figure，也没有 ready-made real-only vs mixed-training 对比图，因此这里不包含这些图。可以使用 `scripts/plot_joint_angle_curves.py` 从 `source_outputs/` 中的 prediction CSV 重新生成 sagittal 和 frontal/xz 角度图。

## 结果总结

以下结果来自 `Project2_Submission/results/*.csv`。

### 各 Stage 总体指标

- Stage 1：RMSE 15.7852 mm，MAE 9.2264 mm，nRMSE 当前不可用。
- Stage 2：RMSE 11.6706 mm，MAE 6.0001 mm，MPJPE 12.4797 mm，nRMSE 当前不可用。
- Stage 3：Rot6D RMSE 0.032253，Rot6D MAE 0.020652，geodesic error 3.3781 deg，nRMSE 当前不可用。
- Stage 4 sagittal continuous weighted：RMSE 3.3414 deg，MAE 2.4106 deg，PCC 0.9969，R2 0.9936，nRMSE 当前不可用。

### Stage 3 每个 joint 的 rotation error

- `left_hip`：geodesic error 2.7733 deg。
- `left_knee`：geodesic error 3.5520 deg。
- `left_ankle`：geodesic error 3.9006 deg。
- `right_hip`：geodesic error 2.7818 deg。
- `right_knee`：geodesic error 3.3124 deg。
- `right_ankle`：geodesic error 3.9485 deg。

### Stage 4 Sagittal 每个角度误差

- `left_hip_sagittal_angle_deg`：RMSE 2.8562 deg，MAE 2.1353 deg，PCC 0.9842，R2 0.9652。
- `left_knee_sagittal_angle_deg`：RMSE 4.0525 deg，MAE 2.9774 deg，PCC 0.9576，R2 0.9109。
- `left_ankle_sagittal_angle_deg`：RMSE 3.0803 deg，MAE 2.2893 deg，PCC 0.9597，R2 0.9180。
- `right_hip_sagittal_angle_deg`：RMSE 2.8692 deg，MAE 2.1459 deg，PCC 0.9836，R2 0.9649。
- `right_knee_sagittal_angle_deg`：RMSE 3.8116 deg，MAE 2.7591 deg，PCC 0.9592，R2 0.9168。
- `right_ankle_sagittal_angle_deg`：RMSE 3.1876 deg，MAE 2.1563 deg，PCC 0.9493，R2 0.9002。

### Stage 4 Frontal/XZ 每个角度误差

- `left_hip_xz_abduction_adduction`：RMSE 4.9088 deg，MAE 3.5032 deg，PCC 0.8552，R2 0.7237。
- `right_hip_xz_abduction_adduction`：RMSE 3.7906 deg，MAE 2.6648 deg，PCC 0.5934，R2 0.3431。
- `left_knee_xz_varus_valgus`：RMSE 6.9374 deg，MAE 4.9561 deg，PCC 0.6827，R2 0.4610。
- `right_knee_xz_varus_valgus`：RMSE 4.6996 deg，MAE 2.8949 deg，PCC 0.7066，R2 0.4973。
- `left_ankle_xz_inversion_eversion`：RMSE 30.9908 deg，MAE 16.4440 deg，PCC 0.5194，R2 0.1106。
- `right_ankle_xz_inversion_eversion`：RMSE 44.4563 deg，MAE 18.4095 deg，PCC -0.0144，R2 -0.7065。

### Subject-level Stage 4 汇总

- 平均 RMSE 最低的 subject：`P4`，RMSE 2.1543 deg，MAE 1.6036 deg。
- 平均 RMSE 最高的 subject：`P2`，RMSE 4.6681 deg，MAE 3.5871 deg。
- `per_subject_metrics.csv` 中包含的 subject 数量：10。

### Trial-level Stage 4 汇总

- RMSE 最低的 trial：`P4 / hemi040102`，RMSE 1.9221 deg，MAE 1.4098 deg。
- RMSE 最高的 trial：`P15 / hemi150103`，RMSE 6.1500 deg，MAE 3.4400 deg。
- `per_trial_metrics.csv` 中包含的 trial 数量：65。

### Real-only vs Mixed Training

当前打包文件中没有 real-only vs mixed 的现成对比图或对比表。本提交包只包含 mixed-training 实验结果。

## 复现说明

- Python 版本：CUDA 训练环境中已验证为 `E:\MyProjects\IMU_Gait_Model\env\python.exe`。
- 主要依赖：PyTorch、NumPy、pandas、scikit-learn、matplotlib。
- 已验证可用的 CUDA 训练环境：`E:\MyProjects\IMU_Gait_Model\env\python.exe`。
- 该环境中 PyTorch 为 `2.5.1+cu121`，`torch.cuda.is_available() = True`，GPU 为 `NVIDIA GeForce RTX 4060 Laptop GPU`。
- 本提交包包含环境文件：
  - `requirements.txt` 用于 pip。
  - `environment.yml` 用于 conda。
  - `ENVIRONMENT.md` 用于环境配置和检查命令。
- 路径策略：所有 submission scripts 都使用 `pathlib.Path` 和 package-relative paths，不依赖本机绝对路径或 IDE 特定路径。
- 推荐从 `Project2_Submission/` 内部运行脚本，例如 `python scripts/evaluate_stage1234.py`。
- 推荐运行顺序：
  1. 使用 `requirements.txt` 或 `environment.yml` 配置环境。
  2. 运行 `python scripts/evaluate_stage1234.py`，从 `source_outputs/` 重新生成 compact CSV summaries。
  3. 运行 `python scripts/plot_joint_angle_curves.py`，从 `source_outputs/` 重新生成关节角度图。
  4. 或运行 `python scripts/train_mixed.py --reproduce_results`，一次性生成结果表格和图。
- 完整 CUDA trial-split 训练已完成一次，报告见 `data_split/cuda_training_report.txt`。
- 完整 CUDA trial-split 训练输出目录为 `training_outputs/mixed_trialsplit_cuda_lr3e4_ep240`。该目录包含 checkpoint 和预测文件，默认被 `.gitignore` 忽略，避免 GitHub 包体过大。
- 复现本包中结果表格和图时，不需要外部 raw data path。
- 当前包内已包含完整训练所需的 compact processed IMU 数据、Mocap label、模型代码和训练代码；只有更上游的原始大体积 IMU / Mocap 文件没有包含。
- 从 `source_outputs/` 复现本包内 metrics / plots 时，不需要 pretrained model checkpoints。

### Self-contained 范围

该文件夹可以独立复现当前打包的数值结果和图表，也可以使用包内 compact processed data/labels 重新训练 trial-level mixed model。checkpoint 不是复现已打包结果所必需的；重新训练会生成新的 checkpoint 到 `training_outputs/`。

## 当前限制

- `Project2_Submission/` 中不包含上游原始大体积 IMU / Mocap 数据，但包含本实验重新训练所需的 compact processed data/labels。
- 不包含模型 checkpoint，例如 `best_model.pt`，也不包含原始 `.npz` prediction arrays。
- 本提交包包含完整模型与训练代码，也包含本实验所需的 compact processed data/labels。`--run_training` 可以直接重新训练；更上游的数据切片/坐标转换仍需要原始大文件。
- nRMSE 不可用，因为原始实验输出没有保存 normalization denominator。
- 真实 IMU 到 Mocap 的精确 temporal lag 当前不可用。
- 当前打包文件中没有记录单一全局 Python 版本和完整 package versions。
- 目标实验文件夹中没有 Stage 1 / Stage 2 / Stage 3 的独立性能图。
- 当前打包文件中没有 real-only vs mixed 的对比图。
- 部分新请求的 frontal/xz 曲线需要使用 `scripts/plot_joint_angle_curves.py` 重新生成。
