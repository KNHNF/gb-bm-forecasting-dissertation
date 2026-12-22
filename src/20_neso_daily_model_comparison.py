"""Daily Diebold-Mariano comparison for the NESO holdout models."""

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
PREDICTIONS = PROC / "neso_daily_model_holdout.parquet"
OUT = RESULTS / "20_neso_daily_model_comparison.csv"


def load_lear_module():
    spec = importlib.util.spec_from_file_location("lear", ROOT / "src" / "05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _comparison_row(
    actual: np.ndarray,
    model_one: np.ndarray,
    model_two: np.ndarray,
    model_one_name: str,
    model_two_name: str,
) -> dict[str, object]:
    lear = load_lear_module()
    dm, p_value, loss_difference = lear.diebold_mariano(
        actual - model_one, actual - model_two, h=1
    )
    better = model_one_name if loss_difference < 0 else model_two_name
    return {
        "comparison": f"{model_one_name}_vs_{model_two_name}",
        "n_days": len(actual),
        "dm_statistic": dm,
        "p_value": p_value,
        "mean_absolute_loss_difference": loss_difference,
        "better_by_absolute_loss": better,
        "bonferroni_alpha": 0.05,
        "statistically_significant": p_value < 0.05,
    }


def compare(
    actual: np.ndarray, ridge: np.ndarray, xgb: np.ndarray, lag1: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame([
        _comparison_row(actual, ridge, xgb, "ridge_daily", "xgb_daily"),
        _comparison_row(actual, ridge, lag1, "ridge_daily", "lag1_daily"),
        _comparison_row(actual, xgb, lag1, "xgb_daily", "lag1_daily"),
    ])


def main() -> None:
    frame = pd.read_parquet(PREDICTIONS)
    result = compare(
        frame["actual_neso_daily_cost_gbp"].to_numpy(),
        frame["pred_ridge"].to_numpy(),
        frame["pred_xgb"].to_numpy(),
        frame["baseline_lag1_gbp"].to_numpy(),
    )
    result.to_csv(OUT, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
