"""Run a minimal package-local pretraining -> Stage-3 fine-tuning smoke test.

This validates that the packaged data, model code, command-line paths, and
checkpoint handoff work from a fresh ``Project2_Submission`` directory.  It is
not a scientific experiment: each training stage uses only a few epochs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).parent.parent
MODEL_CODE = PACKAGE_ROOT / "model_code"


def run_command(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default="P4", help="Held-out and fine-tuned participant for the smoke test.")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs for each smoke-test training call.")
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of an available CUDA device.")
    parser.add_argument("--output_root", default="outputs/smoke_test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = PACKAGE_ROOT / args.output_root
    pretrained = output_root / "pretrained" / f"mixed_real_virtual_trialsplit_test{args.subject}_noP11_virtualTrainOnly"
    finetuned = output_root / "stage3_only_finetune" / args.subject
    cache = output_root / "prepared_caches"
    real_root = PACKAGE_ROOT / "data" / "processed_s1s2_mocap_s3_frame_no_extra_gravity_removal"
    virtual_root = PACKAGE_ROOT / "data" / "pelvis_relative_virtual_imu_real_definition"
    python = str(Path(sys.executable))
    cpu = ["--cpu"] if args.cpu else []

    # Train Stage 1--3 once from packaged data, holding out the same subject
    # that will be used in the following Stage-3-only fine-tuning call.
    run_command(
        [
            python,
            str(MODEL_CODE / "run_mixed_real_virtual_s1s2_stage1234.py"),
            "--real_data_root",
            str(real_root),
            "--virtual_data_root",
            str(virtual_root),
            "--output_dir",
            str(pretrained),
            "--cache_dir",
            str(cache),
            "--test_real_subject",
            args.subject,
            "--exclude_real_subjects",
            "P11",
            "--exclude_virtual_subjects",
            "P11",
            "--exclude_test_subject_virtual",
            "--virtual_train_only",
            "--stage1_label_set",
            "knee_ankle",
            "--real_split_unit",
            "trial",
            "--virtual_split_unit",
            "trial",
            "--seq_len",
            "120",
            "--stride",
            "20",
            "--batch_size",
            str(args.batch_size),
            "--max_epochs",
            str(args.epochs),
            "--patience",
            "1",
            "--learning_rate",
            "3e-4",
            *cpu,
        ]
    )

    expected_checkpoints = [pretrained / stage / "best_model.pt" for stage in ("stage1", "stage2", "stage3")]
    missing = [str(path) for path in expected_checkpoints if not path.exists()]
    if missing:
        raise RuntimeError(f"Pretraining did not create the expected checkpoints: {missing}")

    # Fine-tune only Stage 3 and then compute the final continuous Stage-4
    # trajectory metrics.  This tests the same handoff used by A2/A7.
    run_command(
        [
            python,
            str(MODEL_CODE / "finetune_p10_from_mixed_stage1234.py"),
            "--project_root",
            str(PACKAGE_ROOT),
            "--pretrained_dir",
            str(pretrained),
            "--output_dir",
            str(finetuned),
            "--real_data_root",
            str(real_root),
            "--virtual_data_root",
            str(virtual_root),
            "--subject_id",
            args.subject,
            "--p10_finetune_ratio",
            "1.0",
            "--finetune_seed",
            "1042",
            "--finetune_train_ratio",
            "0.70",
            "--finetune_valid_ratio",
            "0.15",
            "--real_split_unit",
            "trial",
            "--virtual_split_unit",
            "trial",
            "--stage1_label_set",
            "knee_ankle",
            "--exclude_real_subjects",
            "P11",
            "--exclude_virtual_subjects",
            "P11",
            "--exclude_test_subject_virtual",
            "--include_subject_virtual_in_finetune",
            "--stage3_only_finetune",
            "--batch_size",
            "32",
            "--max_epochs",
            str(args.epochs),
            "--patience",
            "1",
            "--learning_rate",
            "1e-3",
            *cpu,
        ]
    )
    run_command(
        [
            python,
            str(MODEL_CODE / "evaluate_stage4_continuous_trial_fusion.py"),
            "--result_dir",
            str(finetuned),
        ]
    )

    required = [
        finetuned / "stage3" / "best_model.pt",
        finetuned / "stage3" / "stage3_predictions.npz",
        finetuned / "stage4" / "continuous_trial_weighted_fusion" / "test_metrics.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Smoke test completed but expected outputs are missing: {missing}")
    print(f"\nPASS: package-local pretraining and Stage-3-only fine-tuning completed under {output_root}")


if __name__ == "__main__":
    main()
