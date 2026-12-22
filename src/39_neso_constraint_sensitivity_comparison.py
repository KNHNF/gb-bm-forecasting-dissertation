"""Metrics and DM comparison for the separate constraint-flow sensitivity."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def main() -> None:
    frame = pd.read_parquet(PROC / "neso_constraint_sensitivity_predictions.parquet")
    wide = frame.pivot(index=["date", "actual"], columns="model", values="prediction").reset_index()
    lear_spec = importlib.util.spec_from_file_location("lear", SRC / "05_lear_baseline.py")
    lear = importlib.util.module_from_spec(lear_spec)
    lear_spec.loader.exec_module(lear)
    actual = wide["actual"].to_numpy()
    base = wide["baseline"].to_numpy()
    constraint = wide["constraint"].to_numpy()
    dm, p_value, difference = lear.diebold_mariano(actual - constraint, actual - base, h=1)
    result = pd.DataFrame([{"n_days": len(actual), "baseline_mae_gbp": np.abs(actual-base).mean(), "constraint_mae_gbp": np.abs(actual-constraint).mean(), "baseline_rmse_gbp": np.sqrt(np.mean((actual-base)**2)), "constraint_rmse_gbp": np.sqrt(np.mean((actual-constraint)**2)), "dm_statistic": dm, "p_value": p_value, "mean_absolute_loss_difference_gbp": difference}])
    result.to_csv(RESULTS / "39_neso_constraint_sensitivity_comparison.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
