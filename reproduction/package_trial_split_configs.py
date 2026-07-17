"""Copy lightweight, whole-trial split definitions into the submission package.

The B1/B2/B3 data-size notebooks intentionally reuse the same historical
trial assignments.  This helper packages only their small CSV configuration
files, never model checkpoints, IMU measurements, or experiment predictions.
Run from the repository root before publishing a refreshed package.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


PACKAGE_ROOT = Path(__file__).parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent
DESTINATION = PACKAGE_ROOT / "reproduction" / "shared" / "source_trial_splits"
SUBJECTS = ("P4", "P7", "P8", "P10", "P15")
RATIOS = (0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0)
SEEDS = (1042, 2042, 3042)


def ratio_label(value: float) -> str:
    return f"ratio{int(round(value * 100)):03d}"


def source_csv(subject: str, ratio: float, seed: int) -> Path:
    """Return the historical split CSV used by the fixed-test sweeps."""
    if subject == "P10" and ratio == 1.0 and seed == 1042:
        return (
            WORKSPACE_ROOT
            / "real_results"
            / "mixed_real_virtual_trialsplit_testP10_noP11_virtualTrainOnly_lr3e4_ep240_finetuneP10_ratio1_withP10virtual"
            / "P10_finetune_split_by_trial.csv"
        )
    return (
        WORKSPACE_ROOT
        / "real_results"
        / f"{subject}_finetune_lr2e4_with{subject}virtual_finetune_rate_sweep"
        / f"{ratio_label(ratio)}_seed{seed}"
        / f"{subject}_finetune_split_by_trial.csv"
    )


def main() -> None:
    records: list[dict[str, object]] = []
    for subject in SUBJECTS:
        for ratio in RATIOS:
            for seed in SEEDS:
                source = source_csv(subject, ratio, seed)
                relative = Path(subject) / f"{ratio_label(ratio)}_seed{seed}" / source.name
                destination = DESTINATION / relative
                record = {
                    "subject_id": subject,
                    "finetune_ratio": ratio,
                    "finetune_seed": seed,
                    "relative_path": relative.as_posix(),
                    "source_exists": source.exists(),
                }
                if source.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                    record["copied"] = True
                else:
                    record["copied"] = False
                records.append(record)

    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest = {
        "purpose": "Original whole-trial train/validation assignments for B1/B2/B3 fixed-test data-size sweeps.",
        "source_experiment_family": "subject-specific finetune-rate sweeps and the P10 ratio=1.0 historical run",
        "records": records,
        "copied_count": sum(bool(record["copied"]) for record in records),
        "missing_count": sum(not bool(record["copied"]) for record in records),
        "missing_note": "A missing CSV corresponds to a historical condition that was never produced; the notebooks skip it rather than invent a replacement split.",
    }
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (DESTINATION / "README.md").write_text(
        "# Source trial splits\n\n"
        "These CSV files preserve the original whole-trial train/validation assignments used by the B1/B2/B3 fixed-test data-size sweeps. "
        "They contain trial IDs and split labels only; no sensor, Mocap, label, prediction, or checkpoint data are included.\n",
        encoding="utf-8",
    )
    print(f"Copied {manifest['copied_count']} split CSV files to {DESTINATION}")
    print(f"Missing historical split CSV files: {manifest['missing_count']}")


if __name__ == "__main__":
    main()
