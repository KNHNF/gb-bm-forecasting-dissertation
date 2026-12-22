"""Test a pre-specified h=48 spike switch on saved availability forecasts."""

from pathlib import Path

import importlib.util
import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def load_lear():
    spec = importlib.util.spec_from_file_location("lear", ROOT / "src" / "05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load_lear()
    predictions = pd.read_parquet(PROC / "predictions_fou2t14d_availability_h48_full.parquet")
    predictions["settlementDate"] = pd.to_datetime(predictions["settlementDate"])
    daily = predictions.pivot_table(index="settlementDate", columns="model", values="prediction", aggfunc="sum")
    actual = predictions.groupby("settlementDate")["approx_cost_gbp"].sum().rename("actual")
    features = pd.read_parquet(PROC / "features.parquet", columns=["settlementDate", "approx_cost_gbp", "approx_cost_gbp_lag48"])
    features["settlementDate"] = pd.to_datetime(features["settlementDate"])
    lag48 = features.groupby("settlementDate")["approx_cost_gbp_lag48"].sum().rename("lag48")
    daily = daily.join(actual).join(lag48).dropna().sort_index()
    history = features.groupby("settlementDate")["approx_cost_gbp"].sum().sort_index()
    thresholds = []
    for day in daily.index:
        prior = history[history.index < day].tail(730)
        thresholds.append(prior.quantile(0.90))
    daily["risk_threshold"] = thresholds
    daily["switch_to_lag48"] = daily["availability"] >= daily["risk_threshold"]
    daily["hybrid"] = np.where(daily["switch_to_lag48"], daily["lag48"], daily["availability"])
    spike = daily["actual"] >= daily["actual"].quantile(0.90)
    rows = []
    for subset, name in ((daily, "all_days"), (daily.loc[spike], "actual_top10pct_days")):
        for model in ("availability", "lag48", "hybrid"):
            error = subset["actual"] - subset[model]
            rows.append({"subset": name, "model": model, "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error ** 2)), "n_days": len(subset)})
    dm, p_value, difference = lear.diebold_mariano(
        daily["actual"].to_numpy() - daily["availability"].to_numpy(),
        daily["actual"].to_numpy() - daily["hybrid"].to_numpy(), h=1
    )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "59_spike_switch_sensitivity_metrics.csv", index=False)
    pd.DataFrame([{"comparison": "availability_vs_hybrid", "dm_statistic": dm, "p_value": p_value, "mean_absolute_loss_difference": difference, "n_days": len(daily), "switch_days": int(daily.switch_to_lag48.sum())}]).to_csv(RESULTS / "59_spike_switch_sensitivity_dm.csv", index=False)
    daily.reset_index().to_csv(RESULTS / "59_spike_switch_daily_predictions.csv", index=False)
    print(metrics.to_string(index=False))
    print(f"DM={dm:.3f}, p={p_value:.4g}, switched {daily.switch_to_lag48.sum()}/{len(daily)} days")


if __name__ == "__main__":
    main()
