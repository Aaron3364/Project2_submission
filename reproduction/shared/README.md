# 共享复现实验配置

`fixed_ratio100_test_trials_by_subject_seed.csv` 从原始 B1 结果目录复制。
它记录 P4、P7、P8、P10、P15 在三个随机 seed 下、finetune ratio=1.0 时的真实 IMU 测试 trial。

B1、B2、B3 使用同一份表，使 data-size 改变时的最终真实 IMU 测试 trial 保持一致。该文件不包含 IMU、Mocap 或标签数据。
