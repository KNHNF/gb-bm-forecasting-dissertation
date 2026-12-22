"""Saved-prediction robustness checks for the constraint-flow sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def score(frame: pd.DataFrame, label: str) -> dict:
    base = np.abs(frame.actual - frame.baseline)
    constraint = np.abs(frame.actual - frame.constraint)
    return {"check": label, "n_days": len(frame), "baseline_mae_gbp": base.mean(), "constraint_mae_gbp": constraint.mean(), "mae_reduction_gbp": (base - constraint).mean(), "mae_reduction_pct": 1 - constraint.mean() / base.mean()}


def main() -> None:
    raw = pd.read_parquet(PROC / "neso_constraint_sensitivity_predictions.parquet")
    frame = raw.pivot(index=["date", "actual"], columns="model", values="prediction").reset_index()
    frame["absolute_error_gain"] = (frame.actual - frame.baseline).abs() - (frame.actual - frame.constraint).abs()
    rows = [score(frame, "all_363_days")]
    for n in (1, 5, 10, 20):
        rows.append(score(frame.drop(frame.nlargest(n, "actual").index), f"exclude_top_{n}_actual_cost_days"))
        rows.append(score(frame.drop(frame.nlargest(n, "absolute_error_gain").index), f"exclude_top_{n}_constraint_gain_days"))
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "42_neso_constraint_robustness.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.4g}"))


if __name__ == "__main__":
    main()
