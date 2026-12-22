"""Same-sample metric and DM comparison for the embedded-feature sensitivity."""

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
PREDICTIONS = PROC / "neso_embedded_sensitivity_predictions.parquet"
OUT = RESULTS / "26_neso_embedded_sensitivity_comparison.csv"


def load_lear_module():
    spec = importlib.util.spec_from_file_location("lear", ROOT / "src" / "05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(actual: np.ndarray, baseline: np.ndarray, embedded: np.ndarray) -> pd.DataFrame:
    lear = load_lear_module()
    dm, p_value, loss_difference = lear.diebold_mariano(
        actual - embedded, actual - baseline, h=1
    )
    return pd.DataFrame([
        {
            "comparison": "embedded_vs_baseline",
            "n_days": len(actual),
            "baseline_mae_gbp": np.mean(np.abs(actual - baseline)),
            "embedded_mae_gbp": np.mean(np.abs(actual - embedded)),
            "baseline_rmse_gbp": np.sqrt(np.mean((actual - baseline) ** 2)),
            "embedded_rmse_gbp": np.sqrt(np.mean((actual - embedded) ** 2)),
            "dm_statistic": dm,
            "p_value": p_value,
            "mean_absolute_loss_difference_gbp": loss_difference,
            "better_by_absolute_loss": "embedded" if loss_difference < 0 else "baseline",
            "statistically_significant_at_5pct": p_value < 0.05,
        }
    ])


def main() -> None:
    frame = pd.read_parquet(PREDICTIONS)
    wide = frame.pivot(index=["date", "actual"], columns="model", values="prediction").reset_index()
    result = compare(
        wide["actual"].to_numpy(),
        wide["baseline"].to_numpy(),
        wide["embedded"].to_numpy(),
    )
    result.to_csv(OUT, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
