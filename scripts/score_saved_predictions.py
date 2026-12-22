"""Recompute development scores from the saved, matched prediction files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NESTED = ROOT / "results/265_nested_predictions.parquet"
BASELINES = ROOT / "results/263_dev_baseline_predictions.parquet"
OUTPUT = ROOT / "results/score_saved_predictions.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_b_dm(loss_difference):
    values = np.asarray(loss_difference, dtype=float)
    count = len(values)
    centred = values - values.mean()
    autocov = np.array([np.dot(centred[lag:], centred[: count - lag]) / count for lag in range(count)])
    weights = 1 - np.arange(1, count) / count
    variance = autocov[0] + 2 * np.dot(weights, autocov[1:])
    if variance <= 0:
        raise ValueError("Non-positive long-run variance")
    return float(values.mean() / np.sqrt(variance / count))


def scores(frame, model):
    error = frame["actual_gbp"] - frame[model]
    return {"mae_gbp": float(error.abs().mean()), "rmse_gbp": float(np.sqrt(np.square(error).mean()))}


def calculate(nested, baseline):
    required_nested = {"date", "actual_gbp", "nested", "block_start"}
    required_baseline = {"date", "actual_gbp", "B1", "B6"}
    if not required_nested <= set(nested) or not required_baseline <= set(baseline):
        raise ValueError("Prediction columns missing")
    for frame in (nested, baseline):
        if frame.date.duplicated().any():
            raise ValueError("Duplicate prediction date")
    matched = nested.merge(baseline[["date", "actual_gbp", "B1", "B6"]], on="date", validate="one_to_one", suffixes=("", "_baseline"))
    if not np.allclose(matched.actual_gbp, matched.actual_gbp_baseline, rtol=0, atol=0):
        raise ValueError("Actuals differ between prediction files")
    if matched[["actual_gbp", "nested", "B1", "B6"]].isna().any().any():
        raise ValueError("Missing prediction or actual")
    matched = matched.sort_values("date")
    result = {"matched_days": len(matched), "overall": {name: scores(matched, name) for name in ("nested", "B1", "B6")}}
    result["rolling_blocks"] = [
        {"block_start": str(pd.Timestamp(start).date()), "days": len(block), **{name: scores(block, name) for name in ("nested", "B1", "B6")}}
        for start, block in matched.groupby("block_start", sort=True)
    ]
    model_loss = (matched.actual_gbp - matched.nested).abs()
    result["fixed_b_dm_b1"] = fixed_b_dm((matched.actual_gbp - matched.B1).abs() - model_loss)
    result["fixed_b_dm_b6"] = fixed_b_dm((matched.actual_gbp - matched.B6).abs() - model_loss)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = calculate(pd.read_parquet(NESTED), pd.read_parquet(BASELINES))
    result["inputs"] = {str(path.relative_to(ROOT)): sha256(path) for path in (NESTED, BASELINES)}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"matched_days={result['matched_days']} nested_mae_gbp={result['overall']['nested']['mae_gbp']:.2f} nested_rmse_gbp={result['overall']['nested']['rmse_gbp']:.2f} fixed_b_dm_b1={result['fixed_b_dm_b1']:.4f} output={args.output}")


if __name__ == "__main__":
    main()
