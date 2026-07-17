# Smoke-Test Record

This record verifies the package-local training path, not scientific model
performance. It was run from the `Project2_Submission` package using the
CUDA-enabled Python environment with `P4` as the holdout/fine-tuning subject
and one epoch per training call.

## Commands Verified

1. `reproduction/smoke_test.py --subject P4 --epochs 1`
   - trains a mixed real + motion-capture-derived virtual IMU subject-holdout
     model for Stage 1, Stage 2, and Stage 3;
   - writes `stage1/best_model.pt`, `stage2/best_model.pt`, and
     `stage3/best_model.pt` below `outputs/smoke_test/pretrained/`;
   - reloads those checkpoints for P4 Stage-3-only fine-tuning; and
   - runs continuous-trial Stage 4 fusion.
2. `run_direct_imu_rot6d_holdout_finetune.py --pretrain_only` with one epoch.
   This verified the separate direct IMU-to-Rot6D checkpoint path used by C3
   and B3.
3. `run_stage3only_fixed_test_ratio_sweep.py` for P4, ratio 1.0, seed 1042,
   with the packaged `shared/source_trial_splits/` CSVs. This verified the B1
   fixed-test data-size interface.

## Observed Checks

- Mixed pretraining loaded 1,657 real windows and 3,350 virtual windows.
- The holdout safety check reported no P4 real or virtual windows in base
  training or validation.
- Stage 3-only fine-tuning loaded the package-local Stage 1--3 checkpoints,
  trained successfully, and produced continuous Stage 4 metrics for two P4
  test trials.
- The continuous Stage 4 smoke-test macro RMSE was 8.5530 degrees. This value
  is expected to be poor because only one epoch was used; it is included only
  to demonstrate that the full execution path completed.

Generated artifacts are deliberately excluded from Git under `outputs/`.
Run the commands above after cloning to recreate them.
