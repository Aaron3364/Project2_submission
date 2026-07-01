# Figures

This folder contains visualization files copied from the target experiment only:

`real_results/mixed_real_no_extra_gravity_plus_virtual_realdef_2shank_domain_aware_stage1_knee_ankle_w120_tuned_lr3e4_ep240`

## Included Figures

- `stage4_mean_angle_trajectory.png`: overall Stage 4 mean angle trajectory plot from the target experiment.
- `stage1234_angle_comparison.png`: same Stage 4 mean trajectory plot copied under a clearer submission filename.
- `stage4_angle_trajectories_by_trial/*.png`: per-trial HIP/KNEE/ANKLE joint-angle trajectory plots from Stage 4 continuous trial weighted fusion. Each plot contains ground truth and prediction curves with legends.

## Not Included

The target experiment folder does not contain separate Stage 1, Stage 2, or Stage 3 performance figures. It stores their quantitative metrics as JSON/CSV instead, summarized under `Project2_Submission/results/`.

The target experiment folder also does not contain a ready-made real-only vs mixed-training comparison figure. To avoid mixing unrelated old figures into this submission, no such comparison plot is included here.

Frontal/xz metrics exist as CSV/TXT in the target experiment, but no frontal/xz curve figures were present in the target experiment folder. The provided plotting script can regenerate sagittal and frontal/xz curves from the CSV outputs when needed.
