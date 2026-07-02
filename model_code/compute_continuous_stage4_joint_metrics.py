#!/usr/bin/env python
"""Compute joint-level metrics from continuous Stage4 angle predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


JOINTS = ["hip", "knee", "ankle"]
SIDES = ["left", "right"]


def metric_values(pred: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    mask = np.isfinite(pred) & np.isfinite(gt)
    pred = pred[mask]
    gt = gt[mask]
    if len(pred) == 0:
        return {"rmse_deg": np.nan, "mae_deg": np.nan, "pcc": np.nan, "r2": np.nan, "n": 0}

    err = pred - gt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    pcc = (
        float(np.corrcoef(pred, gt)[0, 1])
        if len(pred) > 1 and np.std(pred) > 1e-12 and np.std(gt) > 1e-12
        else np.nan
    )
    denom = float(np.sum((gt - np.mean(gt)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / denom) if denom > 1e-12 else np.nan
    return {"rmse_deg": rmse, "mae_deg": mae, "pcc": pcc, "r2": r2, "n": int(len(pred))}


def collect_values(data: pd.DataFrame, joint: str, sides: list[str]) -> tuple[np.ndarray, np.ndarray]:
    pred_parts = []
    gt_parts = []
    for side in sides:
        angle = f"{side}_{joint}_sagittal_angle_deg"
        pred_parts.append(data[f"pred_{angle}"].to_numpy(dtype=np.float64))
        gt_parts.append(data[f"gt_{angle}"].to_numpy(dtype=np.float64))
    return np.concatenate(pred_parts), np.concatenate(gt_parts)


def compute_joint_metrics(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for joint in JOINTS:
        pred, gt = collect_values(data, joint, SIDES)
        rows.append({"side_scope": "left+right", "side": "both", "joint": joint, **metric_values(pred, gt)})
    for side in SIDES:
        for joint in JOINTS:
            pred, gt = collect_values(data, joint, [side])
            rows.append({"side_scope": side, "side": side, "joint": joint, **metric_values(pred, gt)})
    pred_all = []
    gt_all = []
    for joint in JOINTS:
        pred, gt = collect_values(data, joint, SIDES)
        pred_all.append(pred)
        gt_all.append(gt)
    rows.insert(0, {"side_scope": "left+right", "side": "both", "joint": "overall", **metric_values(np.concatenate(pred_all), np.concatenate(gt_all))})
    return pd.DataFrame(rows)


def write_text_summary(path: Path, metrics: pd.DataFrame, title: str) -> None:
    lines = [
        title,
        "",
        f"{'Scope':<12} {'Side':<8} {'Joint':<10} {'RMSE(deg)':>10} {'MAE(deg)':>10} {'PCC':>8} {'R2':>8} {'N':>8}",
        "-" * 82,
    ]
    for row in metrics.to_dict(orient="records"):
        lines.append(
            f"{row['side_scope']:<12} {row['side']:<8} {row['joint']:<10} {row['rmse_deg']:10.4f} "
            f"{row['mae_deg']:10.4f} {row['pcc']:8.4f} {row['r2']:8.4f} {int(row['n']):8d}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", required=True, help="Continuous weighted Stage4 prediction CSV.")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--title", default="Stage4 continuous weighted joint-level metrics")
    args = parser.parse_args()

    input_csv = Path(args.input_csv).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_csv)
    metrics = compute_joint_metrics(data)
    metrics.to_csv(output_dir / "joint_metrics.csv", index=False)
    (output_dir / "joint_metrics.json").write_text(
        json.dumps({"input_csv": str(input_csv), "metrics": metrics.to_dict(orient="records")}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_text_summary(output_dir / "joint_metrics.txt", metrics, args.title)

    print(output_dir / "joint_metrics.txt")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
