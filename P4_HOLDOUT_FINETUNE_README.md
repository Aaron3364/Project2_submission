# P4 Holdout + Fine-tuning 实验说明

本文件记录同步到 `Project2_Submission` 中的 P4 相关实验代码。

## 实验目标

在 mixed real IMU + virtual IMU 的 Stage1-Stage4 框架下，进行严格的 P4 holdout 测试，并在此基础上用 P4 的真实 IMU trial 与 P4 virtual IMU 数据进行 fine-tuning。

## Base 训练逻辑

- Test real subject: `P4`
- Excluded subject: `P11`
- Base 训练阶段不使用 P4 real IMU
- Base 训练阶段也不使用 P4 virtual IMU
- 剩余 virtual IMU 只进入 training set，不进入 validation/test
- real IMU 按 trial 划分
- virtual IMU 按 trial 处理
- Stage1 label set: `knee_ankle`
- Window length: `120`
- Stride: `20`
- Base learning rate: `3e-4`
- Base max epochs: `240`

## Fine-tuning 逻辑

- Fine-tune subject: `P4`
- Fine-tune ratio: `1.0`
- P4 real IMU trial 按 `70/15/15` 划分为 train/validation/test
- P4 virtual IMU 加入 fine-tune train set
- Fine-tune learning rate: `1e-4`
- Fine-tune max epochs: `80`

## 新增入口

从 `Project2_Submission` 根目录运行：

```bash
python scripts/run_p4_holdout_finetune.py --dry_run
```

确认路径和参数无误后，运行完整实验：

```bash
python scripts/run_p4_holdout_finetune.py --all
```

如需快速 smoke test：

```bash
python scripts/run_p4_holdout_finetune.py --all --max_epochs_base 1 --max_epochs_finetune 1 --base_output_dir training_outputs/p4_smoke_base --finetune_output_dir training_outputs/p4_smoke_finetune
```

## 输出位置

默认输出到：

```text
Project2_Submission/training_outputs/p4_holdout_base_noP11_virtualTrainOnly_lr3e4_ep240/
Project2_Submission/training_outputs/p4_holdout_finetune_ratio1_withP4virtual/
```

连续时间轴 Stage4 评估会保存到：

```text
stage4/continuous_trial_weighted_fusion/
```

其中包括：

- `stage4_continuous_weighted_angle_predictions.csv`
- `paretic_side_angle_metrics_continuous_weighted.csv`
- `paretic_side_angle_metrics_continuous_weighted.txt`
- `joint_metrics.csv`
- `joint_metrics.txt`

## 已同步的参考结果

参考结果摘要保存于：

```text
Project2_Submission/results/p4_holdout_finetune_summary.csv
```

对应原始实验：

```text
real_results/mixed_real_virtual_trialsplit_testP4_noP11_virtualTrainOnly_lr3e4_ep240_finetuneP4_ratio1_withP4virtual
```

