"""Seasonal-feature h=48 sensitivity for LSTM, completing the three-model
seasonal test (XGBoost: 80, LEAR: 82, LSTM: this script).

07_lstm_model.py's CALENDAR_FEATURES is a module-level constant that
build_arrays()/run_lstm() read directly, and LSTMForecaster already sizes
its calendar input dynamically to cal.shape[1] (see _fit_window's n_cal
argument), so extending CALENDAR_FEATURES before calling run_lstm is
sufficient, no architecture change needed.

Honest cost warning, from 07's own docstring: "A daily LSTM refit over
the 679 test days costs hours on CPU." This script runs the full model
TWICE (baseline, then with month_sin/month_cos), at the default 7-day
refit cadence. Expect a genuinely long run, this is not a quick sensitivity
the way the XGBoost/LEAR versions were.
"""

import importlib.util
import time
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
    lstm_mod = load("07_lstm_model.py", "lstm_baseline")
    lear = lstm_mod.lear

    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    month = df["settlementDate"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    base_calendar = list(lstm_mod.CALENDAR_FEATURES)

    print("=== LSTM baseline ===")
    t0 = time.time()
    lstm_mod.CALENDAR_FEATURES = base_calendar
    pred_baseline = lstm_mod.run_lstm(df, horizon=48)
    print(f"baseline run took {(time.time() - t0) / 60:.1f} min")

    print("=== LSTM + seasonal ===")
    t1 = time.time()
    lstm_mod.CALENDAR_FEATURES = base_calendar + SEASONAL_FEATURES
    pred_seasonal = lstm_mod.run_lstm(df, horizon=48)
    print(f"seasonal run took {(time.time() - t1) / 60:.1f} min")

    merged = pred_baseline.merge(
        pred_seasonal[["settlementDate", "settlementPeriod", "pred_lstm"]].rename(
            columns={"pred_lstm": "pred_seasonal"}),
        on=["settlementDate", "settlementPeriod"])
    merged = merged.rename(columns={"pred_lstm": "pred_baseline"})

    actual = merged[lear.TARGET].to_numpy()
    daily = merged.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("pred_baseline", "sum"), seasonal=("pred_seasonal", "sum")
    ).reset_index()
    rows = []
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
    merged.to_parquet(PROC / "predictions_seasonal_lstm_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "83_seasonal_lstm_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "83_seasonal_lstm_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
