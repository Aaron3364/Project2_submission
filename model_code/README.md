# Model Code

This folder contains the model and pipeline code needed for the Project2 Stage1-Stage4 experiment.

## Main Entry Points

- `run_mixed_real_virtual_s1s2_stage1234.py`
  - Full mixed real + virtual IMU training pipeline.
  - Uses domain-aware input.
  - Stage 1 label set can be `knee_ankle`.
  - This is the pipeline corresponding to the packaged target experiment.

- `run_s1s2_mocap_s3_frame_stage1234.py`
  - Full real-only two-shank IMU training pipeline.

- `run_single_gait_cycle_stage1234.py`
  - Shared utilities for scaling, datasets, training, prediction, metrics, and Stage 4 angle conversion.

## Model Modules

- `model_stage1.py`
  - TCN + BiGRU + attention model for Stage 1.
- `model_stage2.py`
  - Residual BiGRU + attention model for Stage 2.
- `model_stage3.py`
  - TCN + BiGRU + Rot6D head for Stage 3.
- `rotation_utils.py`
  - Rot6D to rotation matrix conversion and geodesic rotation loss/error utilities.

## Stage 4 Utilities

- `angle_utils_stage4.py`
  - Sagittal-plane HIP / KNEE / ANKLE angle computation and plotting utilities.
- `angle_utils_stage4_xz.py`
  - Frontal/XZ-plane angle computation utilities.
- `compute_sagittal_angles.py`
  - Mocap-direct sagittal angle helper.
- `evaluate_stage4_continuous_trial_fusion.py`
  - Center-weighted continuous trial fusion for Stage 4 predictions.
- `compute_continuous_stage4_side_metrics.py`
  - Healthy/paretic side Stage4 metrics from continuous weighted-fusion angle predictions.
- `compute_continuous_stage4_joint_metrics.py`
  - Hip/knee/ankle Stage4 joint-level metrics from continuous weighted-fusion angle predictions.
- `compute_mixed_stage4_frontal_xz_error.py`
  - Frontal/XZ evaluation for the mixed experiment.

## P4 Holdout + Fine-tuning Entry Point

The package also includes a P4-specific reproduction wrapper:

```bash
python scripts/run_p4_holdout_finetune.py --dry_run
python scripts/run_p4_holdout_finetune.py --all
```

This wrapper runs the strict P4 real-IMU holdout base experiment, then fine-tunes
on P4 real trials plus P4 virtual IMU windows.  It also regenerates continuous
Stage4 fusion metrics, healthy/paretic side metrics, and joint-level metrics.
Outputs are written under `Project2_Submission/training_outputs/`.

## Data Requirement

The code is complete, but raw/processed data are not included in this GitHub-oriented package. To run full training from this folder, place the required datasets under:

```text
Project2_Submission/data/
|-- processed_s1s2_mocap_s3_frame_no_extra_gravity_removal/
|-- pelvis_relative_virtual_imu_real_definition/
|-- all_subject_pelvis_relative_coordinates/
|-- all_subject_all_lower_joint_gt/
|-- all_subject_lower_limb_rotation_6d/
`-- Paretic_Info.csv
```

Then run:

```bash
python scripts/train_mixed.py --run_training
```

For reproducing the already packaged result tables and plots, the raw data are not required:

```bash
python scripts/train_mixed.py --reproduce_results
```
