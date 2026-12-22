"""Blocked time-series cross-validation across multiple, non-overlapping
historical test windows (item H83 on the vault's candidate list), a real
robustness check the headline evaluation has never had: script 06's own
evaluation uses exactly ONE fixed test window (the final 2 years). Script
58's "quarterly stability" splits predictions from that SAME fixed window
into quarters after the fact, it does not retrain on genuinely different
historical periods. This script does: three separate 3-month windows,
each with its own full daily rolling refit (identical calibration-window
logic to script 06's run_xgb, reused directly, not reimplemented), at
different points in the sample's history, chosen to sit before the
headline test window (2024-06-30 to 2026-06-29) so none overlap it or
each other.

Windows: Jan-Mar 2021, Jan-Mar 2022, Jan-Mar 2023. Each needs the full
730-day calibration lookback available before it starts (earliest
possible start given the 2019-01-02 data start is ~2021-01), so 2021 is
the earliest feasible window, not an arbitrary choice.

Outputs:
  results/106_blocked_cv_metrics.csv
  results/106_blocked_cv_dm.csv
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lear = _load_module("lear_baseline", "05_lear_baseline.py")
xgb_module = _load_module("xgboost_model", "06_xgboost_model.py")

WINDOWS = [
    ("2021Q1", "2021-01-01", "2021-03-31"),
    ("2022Q1", "2022-01-01", "2022-03-31"),
    ("2023Q1", "2023-01-01", "2023-03-31"),
]


def run_window(df: pd.DataFrame, features: list, window_start: str, window_end: str) -> pd.DataFrame:
    start = pd.Timestamp(window_start)
    end = pd.Timestamp(window_end)
    test_dates = df.loc[(df.settlementDate >= start) & (df.settlementDate <= end),
                         "settlementDate"].sort_values().unique()

    preds = []
    for day in test_dates:
        calib_start = day - pd.Timedelta(days=xgb_module.CALIB_DAYS)
        train = df[(df.settlementDate >= calib_start) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if test.empty or len(train) < 1000:
            continue
        model = xgb_module.XGBRegressor(**xgb_module.XGB_PARAMS)
        model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
        out = test[["settlementDate", "settlementPeriod", lear.TARGET]].copy()
        out["pred_xgb"] = model.predict(test[features].to_numpy())
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def main(horizon: int = 48):
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    features = lear.admissible_features(df, horizon)

    metric_rows, dm_rows = [], []
    t0 = time.time()
    for label, start, end in WINDOWS:
        print(f"\n=== Window {label}: {start} to {end} ===")
        preds = run_window(df, features, start, end)
        preds = lear.add_benchmarks(preds, df)
        preds = preds.dropna(subset=["bench_lag48"])

        y = preds[lear.TARGET].to_numpy()
        model_pred = preds["pred_xgb"].to_numpy()
        naive_pred = preds["bench_lag48"].to_numpy()

        daily = preds.groupby("settlementDate").agg(
            actual=(lear.TARGET, "sum"), model=("pred_xgb", "sum"), naive=("bench_lag48", "sum"))

        for level, y_arr, m_arr, n_arr, nw in (
            ("per_SP", y, model_pred, naive_pred, horizon),
            ("per_day", daily["actual"].to_numpy(), daily["model"].to_numpy(), daily["naive"].to_numpy(), 1),
        ):
            model_mae = np.mean(np.abs(y_arr - m_arr))
            naive_mae = np.mean(np.abs(y_arr - n_arr))
            dm, p, dbar = lear.diebold_mariano(y_arr - n_arr, y_arr - m_arr, h=nw)
            metric_rows.append({"window": label, "level": level, "model_mae": model_mae,
                                 "naive_mae": naive_mae, "rmae": model_mae / naive_mae, "n": len(y_arr)})
            dm_rows.append({"window": label, "level": level, "comparison": "naive_vs_xgb",
                             "dm_statistic": dm, "p_value": p, "mean_absolute_loss_difference": dbar,
                             "n": len(y_arr), "newey_west_horizon": nw})
        print(f"  per_SP:  model MAE {metric_rows[-2]['model_mae']:,.0f}  "
              f"naive MAE {metric_rows[-2]['naive_mae']:,.0f}  rMAE {metric_rows[-2]['rmae']:.3f}")
        print(f"  per_day: model MAE {metric_rows[-1]['model_mae']:,.0f}  "
              f"naive MAE {metric_rows[-1]['naive_mae']:,.0f}  rMAE {metric_rows[-1]['rmae']:.3f}")

    print(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min")
    metrics = pd.DataFrame(metric_rows)
    dm_df = pd.DataFrame(dm_rows)
    metrics.to_csv(RESULTS / "106_blocked_cv_metrics.csv", index=False)
    dm_df.to_csv(RESULTS / "106_blocked_cv_dm.csv", index=False)
    print("\n" + metrics.to_string(index=False))
    print("\n" + dm_df.to_string(index=False))
    print(f"\nSaved results to results/106_blocked_cv_*.csv")


if __name__ == "__main__":
    main()
