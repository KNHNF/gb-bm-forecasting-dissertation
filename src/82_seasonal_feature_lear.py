"""Seasonal-feature h=48 sensitivity for LEAR (and, separately,
82b for LSTM), completing the fair test that 80_seasonal_feature_h48.py
could not run for XGBoost: LEAR is linear, so unlike a tree ensemble it
cannot already split on a raw month integer to recover cyclical
structure, a sin/cos encoding is the kind of feature that specifically
helps a model like this, not one that already has month/season as raw
inputs by tree-splitting convenience.

Reuses 05_lear_baseline.py's run_lear() unmodified, called twice: once
with the existing admissible feature set, once with month_sin/month_cos
added, exactly the same design as every other sensitivity in this
pipeline.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

SEASONAL_FEATURES = ["month_sin", "month_cos"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    month = df["settlementDate"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    baseline_features = lear.admissible_features(df, 48)
    print("=== LEAR baseline ===")
    pred_baseline = lear.run_lear(df, baseline_features, horizon=48)
    print("=== LEAR + seasonal ===")
    pred_seasonal = lear.run_lear(df, baseline_features + SEASONAL_FEATURES, horizon=48)

    merged = pred_baseline.merge(
        pred_seasonal[["settlementDate", "settlementPeriod", "pred_lear"]].rename(
            columns={"pred_lear": "pred_seasonal"}),
        on=["settlementDate", "settlementPeriod"])
    merged = merged.rename(columns={"pred_lear": "pred_baseline"})

    actual = merged[lear.TARGET].to_numpy()
    rows = []
    daily = merged.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("pred_baseline", "sum"), seasonal=("pred_seasonal", "sum")
    ).reset_index()
    for level, y, base_pred, seas_pred, n in (
        ("per_SP", actual, merged["pred_baseline"].to_numpy(), merged["pred_seasonal"].to_numpy(), len(merged)),
        ("per_day", daily["actual"].to_numpy(), daily["baseline"].to_numpy(), daily["seasonal"].to_numpy(), len(daily)),
    ):
        for name, pred in (("baseline", base_pred), ("seasonal", seas_pred)):
            error = y - pred
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": n})

    dm_sp = lear.diebold_mariano(actual - merged["pred_baseline"].to_numpy(),
                                  actual - merged["pred_seasonal"].to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily["actual"].to_numpy() - daily["baseline"].to_numpy(),
                                   daily["actual"].to_numpy() - daily["seasonal"].to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_seasonal", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(merged), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_seasonal", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    merged.to_parquet(PROC / "predictions_seasonal_lear_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "82_seasonal_lear_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "82_seasonal_lear_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
