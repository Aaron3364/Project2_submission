"""Plot a like-for-like fine-tuning data-size comparison for C4, B3, and C5.

The three source experiments use the same fixed ratio=1.0 real-test trials
for each participant/seed.  Their primary result is the arithmetic mean of
the six continuous, Hann-fused Stage-4 sagittal-angle RMSE values.  C4 and C5
already store cross-subject means.  B3 stores one mean per participant, so
this script first calculates its unweighted cross-subject arithmetic mean at
each available data fraction.

Run from the repository root:
    python Project2_Submission/model_code/plot_datasize_comparison_c4_b3_c5.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT / "real_results"

C5_CSV = (
    RESULTS_ROOT
    / "c5_direct_imu_rot6d_stage3only_finetune_lr1e3_with_subject_virtual_datasize_sweep_fixed_ratio100_testset"
    / "cross_subject_fixed_ratio100_testset_direct_macro_6angle_rmse.csv"
)
C4_CSV = (
    RESULTS_ROOT
    / "c4_realonly_pretrain_realonly_stage3only_finetune_lr1e3_datasize_sweep_fixed_ratio100_testset"
    / "cross_subject_fixed_ratio100_testset_realonly_macro_6angle_rmse.csv"
)
B3_WIDE_CSV = (
    RESULTS_ROOT
    / "b3_P4_P7_P8_P10_P15_stage3only_finetune_lr1e3_with_subject_virtual_finetune_rate_sweep_fixed_ratio100_testset"
    / "wide_fixed_ratio100_testset_macro_6angle_rmse.csv"
)
OUTPUT_DIR = RESULTS_ROOT / "datasize_comparison_c4_b3_c5_stage3only_lr1e3"


def read_cross_subject_mean(path: Path) -> list[dict[str, float | int]]:
    """Read an already aggregated C4/C5 result table."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {
                "finetune_rate": float(row["finetune_rate"]),
                "macro_rmse_deg": float(row["mean_macro_6angle_rmse_deg"]),
                "subject_count": int(row["subject_count"]),
            }
            for row in csv.DictReader(handle)
        ]


def read_b3_cross_subject_mean(path: Path) -> list[dict[str, float | int]]:
    """Average B3's per-subject means at each real-data fraction."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    subjects = [name for name in rows[0] if name != "finetune_rate"]
    aggregated: list[dict[str, float | int]] = []
    for row in rows:
        values = [float(row[subject]) for subject in subjects if row[subject].strip()]
        aggregated.append(
            {
                "finetune_rate": float(row["finetune_rate"]),
                "macro_rmse_deg": sum(values) / len(values),
                "subject_count": len(values),
            }
        )
    return aggregated


def main() -> None:
    sources = {
        "C4: staged, real IMU only": read_cross_subject_mean(C4_CSV),
        "B3: staged, real + virtual IMUs": read_b3_cross_subject_mean(B3_WIDE_CSV),
        "C5: direct IMU-to-Rot6D, real + virtual IMUs": read_cross_subject_mean(C5_CSV),
    }
    for path in (C4_CSV, B3_WIDE_CSV, C5_CSV):
        if not path.is_file():
            raise FileNotFoundError(f"Required source result is missing: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    combined_rows: list[dict[str, str | float | int]] = []
    for method, rows in sources.items():
        for row in rows:
            combined_rows.append({"method": method, **row})

    summary_path = OUTPUT_DIR / "c4_b3_c5_datasize_macro_rmse_comparison.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "finetune_rate", "macro_rmse_deg", "subject_count"],
        )
        writer.writeheader()
        writer.writerows(combined_rows)

    plt.figure(figsize=(8.2, 5.0))
    styles = {
        "C4: staged, real IMU only": {"color": "#C44E52", "marker": "s"},
        "B3: staged, real + virtual IMUs": {"color": "#4C72B0", "marker": "o"},
        "C5: direct IMU-to-Rot6D, real + virtual IMUs": {"color": "#55A868", "marker": "^"},
    }
    for method, rows in sources.items():
        rows = sorted(rows, key=lambda row: float(row["finetune_rate"]))
        plt.plot(
            [float(row["finetune_rate"]) for row in rows],
            [float(row["macro_rmse_deg"]) for row in rows],
            label=method,
            linewidth=2.0,
            markersize=6,
            **styles[method],
        )

    plt.xlabel("Real fine-tuning trial data fraction")
    plt.ylabel("Continuous Stage-4 six-angle macro RMSE (deg)")
    plt.title("Fine-tuning data-size comparison (learning rate = 1e-3)")
    plt.xticks([0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0])
    plt.grid(True, linestyle="--", linewidth=0.7, alpha=0.45)
    plt.legend(frameon=True)
    plt.tight_layout()
    for suffix in ("png", "pdf"):
        plt.savefig(OUTPUT_DIR / f"c4_b3_c5_datasize_macro_rmse_comparison.{suffix}", dpi=300)
    plt.close()

    note = "\n".join(
        [
            "C4/B3/C5 fine-tuning data-size comparison.",
            "Metric: arithmetic mean of six continuous Hann-fused Stage-4 sagittal joint-angle RMSE values.",
            "Each point is the unweighted arithmetic mean across available participants; each participant result is the mean of three random trial splits.",
            "All ratios use the same participant/seed-specific real test trials fixed at ratio=1.0.",
            "P7 has no ratio=0.3 source split, so that point averages four participants; all other points average five.",
            "C4: staged pipeline with real IMU data only in pretraining and fine-tuning.",
            "B3: staged pipeline with target virtual IMU trials as auxiliary fine-tuning training data.",
            "C5: direct domain-aware IMU-to-Rot6D model with target virtual IMU trials as auxiliary fine-tuning training data.",
        ]
    )
    (OUTPUT_DIR / "README.txt").write_text(note + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(f"Wrote {OUTPUT_DIR / 'c4_b3_c5_datasize_macro_rmse_comparison.png'}")


if __name__ == "__main__":
    main()
