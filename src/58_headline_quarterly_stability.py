"""Describe quarterly h=48 XGBoost stability from saved headline predictions."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def main() -> None:
    df = pd.read_parquet(PROC / "predictions_xgb_h48.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    required = ["approx_cost_gbp", "pred_xgb", "bench_lag48"]
    df = df.dropna(subset=required).copy()
    df["quarter"] = df["settlementDate"].dt.to_period("Q").astype(str)
    rows = []
    for quarter, group in df.groupby("quarter", sort=True):
        actual = group["approx_cost_gbp"].to_numpy()
        model_error = actual - group["pred_xgb"].to_numpy()
        benchmark_error = actual - group["bench_lag48"].to_numpy()
        model_mae = np.mean(np.abs(model_error))
        benchmark_mae = np.mean(np.abs(benchmark_error))
        rows.append({
            "quarter": quarter,
            "n_settlement_periods": len(group),
            "n_days": group["settlementDate"].nunique(),
            "xgb_mae_gbp_per_sp": model_mae,
            "lag48_mae_gbp_per_sp": benchmark_mae,
            "rMAE_xgb_vs_lag48": model_mae / benchmark_mae,
            "xgb_rmse_gbp_per_sp": np.sqrt(np.mean(model_error ** 2)),
        })
    output = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output.to_csv(RESULTS / "58_headline_quarterly_stability.csv", index=False)
    print(output.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))


if __name__ == "__main__":
    main()
