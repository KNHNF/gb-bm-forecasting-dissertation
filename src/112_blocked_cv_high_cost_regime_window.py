"""Extends src/106's blocked cross-validation with a fourth window
specifically chosen inside the high-cost regime identified by src/92's
Markov model (2023: 52.6% high-cost-regime days, part of the 2022-2026
sustained rise), to check whether the headline model's advantage over
naive also holds during the harder, more volatile regime, not just the
earlier, calmer years src/106 covered (2021/2022/2023 Q1, all mostly
low-to-moderate regime years per src/92's yearly share table).

Window: Oct-Dec 2023 (2023Q4), chosen because it sits entirely before
the headline test window (2024-06-30 onward, no overlap) and inside a
year with substantial high-cost-regime presence.

Reuses src/106's run_window function directly, not reimplemented.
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
blocked_cv = _load_module("blocked_cv", "106_blocked_cv_multiple_windows.py")

WINDOW = ("2023Q4_high_cost_regime", "2023-10-01", "2023-12-31")


def main(horizon: int = 48):
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    features = lear.admissible_features(df, horizon)

    label, start, end = WINDOW
    print(f"=== Window {label}: {start} to {end} ===")
    t0 = time.time()
    preds = blocked_cv.run_window(df, features, start, end)
    preds = lear.add_benchmarks(preds, df)
    preds = preds.dropna(subset=["bench_lag48"])

    y = preds[lear.TARGET].to_numpy()
    model_pred = preds["pred_xgb"].to_numpy()
    naive_pred = preds["bench_lag48"].to_numpy()

    daily = preds.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), model=("pred_xgb", "sum"), naive=("bench_lag48", "sum"))

    metric_rows, dm_rows = [], []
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

    print(f"Runtime: {(time.time() - t0) / 60:.1f} min")
    metrics = pd.DataFrame(metric_rows)
    dm_df = pd.DataFrame(dm_rows)
    metrics.to_csv(RESULTS / "112_blocked_cv_high_cost_regime_metrics.csv", index=False)
    dm_df.to_csv(RESULTS / "112_blocked_cv_high_cost_regime_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm_df.to_string(index=False))


if __name__ == "__main__":
    main()
