# Source Outputs

This folder contains the minimal experiment outputs needed to reproduce the packaged summary tables and plots without reading files outside `Project2_Submission`.

The files were copied from:

`real_results/mixed_real_no_extra_gravity_plus_virtual_realdef_2shank_domain_aware_stage1_knee_ankle_w120_tuned_lr3e4_ep240`

Included content:

- Stage 1, Stage 2, and Stage 3 test metric JSON files.
- Stage 4 sagittal-plane per-angle and per-trial metrics.
- Stage 4 sagittal-plane continuous angle prediction CSV.
- Stage 4 frontal/xz-plane hip-angle metrics and prediction CSV.

These files are sufficient for:

```bash
python scripts/evaluate_stage1234.py
python scripts/plot_joint_angle_curves.py
python scripts/train_mixed.py --reproduce_results
```

They are not sufficient for full neural network retraining. Full retraining still requires the original raw/processed IMU and Mocap datasets, plus the original training pipeline.
