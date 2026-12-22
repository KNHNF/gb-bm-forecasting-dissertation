"""
LEAR baseline with rolling-window out-of-sample evaluation.

Model: LASSO Estimated AutoRegressive (LEAR), the standard statistical
benchmark in electricity price forecasting (Lago et al. 2021; O'Connor
et al. 2024). LASSO regression on lagged/rolling/calendar features,
re-estimated once per day on a rolling calibration window.

Forecast horizon (choose with --horizon):
  h=1  one-step-ahead (30 min). Every lag/rolling/calendar feature is
       admissible because it is realised before the target SP.
  h=48 day-ahead. The whole of day D is forecast before D starts, so only
       information available by the end of D-1 is admissible: features
       lagged 48 SP or more, plus deterministic calendar. lag1, lag2 and
       roll48 are EXCLUDED for h=48 because they use same-day values not
       known at forecast time (leakage). See admissible_features().

Setup common to both horizons:
  - Target: approx_cost_gbp (GBP per settlement period). This is a proxy
    for aggregate GB balancing cost, validated against NESO published daily
    balancing cost in 06_reconcile_target.py (full-sample ratio 1.04,
    daily Spearman 0.74). It is gross accepted BM volume valued at the
    cashout price, NOT the true per-action cost; see that script.
  - Calibration window: rolling CALIB_DAYS, refit daily.
  - Test period: final TEST_YEARS of the data.
  - Alpha selection: LassoLarsIC(AIC), features standardised per window.
  - Target transform: variance-stabilising arcsinh after median/MAD
    normalisation (Uniejewski & Weron 2018). Predictions are clipped to
    the calibration range in transformed space, then inverted to GBP.
    LIMITATION: clipping means the model cannot predict a cost above the
    historical maximum, so it structurally under-predicts new spikes. This
    is reported via the spike-conditional metric below and must be stated
    as a limitation.

Benchmarks (persistence, computed from a continuous SP index so no reliance
on precomputed lag columns):
  - naive_lag1:   cost one SP ago
  - naive_lag48:  cost at same SP yesterday (daily seasonal)
  - naive_lag336: cost at same SP last week (weekly seasonal)

Evaluation:
  - Per-SP metrics: MAE, RMSE, rMAE vs naive_lag48 (Lago et al.).
  - Daily-aggregate metrics (GBP/day): the novelty target is aggregate cost,
    so predictions and actuals are summed per day and scored there too.
  - Spike-conditional MAE: error on the top-decile actual-cost SPs, to show
    whether the expensive periods (the ones that matter) are caught.
  - Diebold-Mariano: absolute-error loss, Newey-West variance with lag set
    to the horizon. Reported WITH an effect size (mean loss differential and
    MAE ratio), because with ~30k observations the p-value is ~0 for any
    trivial difference and is not on its own evidence of a useful gap. A
    Bonferroni-adjusted threshold guards the multiple pairwise comparisons.

Inputs:  data/processed/features.parquet
Outputs: data/processed/predictions_lear_h{H}.parquet
         results/05_lear_metrics_h{H}.csv
"""

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoLarsIC
from sklearn.preprocessing import StandardScaler

import mlflow_utils
from arcticdb_features import load_features

# LARS drops collinear regressors (SBP == SSP under single pricing) and warns
# every fit; harmless, so silence it.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---- CONFIG -------------------------------------------------------

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TARGET = "approx_cost_gbp"
CALIB_DAYS = 730          # rolling calibration window length (override: --calib)
TEST_YEARS = 2            # evaluate on the final N years
SP_PER_DAY = 48
SPIKE_QUANTILE = 0.90     # top decile of actual cost = "spike" periods

CALENDAR_FEATURES = ["hour", "half_hour", "day_of_week",
                     "month", "is_weekend", "season"]


def admissible_features(df: pd.DataFrame, horizon: int) -> list[str]:
    """Features known at forecast time for the given horizon.

    h=1:  all lag/roll columns + calendar.
    h>=2: only columns lagged >= horizon (and >= 48 rolling excluded),
          plus calendar. For the day-ahead task (h=48) this leaves the
          48-SP lags and calendar; lag1/lag2/roll48 would leak same-day
          data not available when the whole day is forecast in advance.
    """
    lag_roll = [c for c in df.columns if "_lag" in c or "_roll" in c]
    if horizon <= 1:
        admissible = lag_roll
    else:
        admissible = []
        for c in lag_roll:
            if "_roll" in c:
                continue  # rolling mean ends at t-1, not admissible day-ahead
            lag = int(c.split("_lag")[-1])
            if lag >= horizon:
                admissible.append(c)
    return admissible + CALENDAR_FEATURES


# ---- BENCHMARKS ---------------------------------------------------

def add_benchmarks(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Attach persistence benchmarks from a continuous SP index.

    Builds a gap-aware ordering (date, period) over the full sample and
    shifts the realised target by 1, 48 and 336 SP. Rows where a shift
    crosses a data gap simply carry the shifted value; downstream metrics
    drop any benchmark NaNs.
    """
    full = df[["settlementDate", "settlementPeriod", TARGET]].copy()
    full = full.sort_values(["settlementDate", "settlementPeriod"])
    for lag, name in [(1, "bench_lag1"), (48, "bench_lag48"), (336, "bench_lag336")]:
        full[name] = full[TARGET].shift(lag)
    bench = full.drop(columns=[TARGET])
    return preds.merge(bench, on=["settlementDate", "settlementPeriod"], how="left")


FEATURES_TAG = os.environ.get("GBBM_FEATURES_TAG", "")  # "_aligned" reads features_aligned.parquet and tags outputs

# ---- DIEBOLD-MARIANO ----------------------------------------------

def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1):
    """DM test, absolute-error loss, Newey-West variance with lag h-1.

    Negative statistic means model 1 (e1) is more accurate. Returns
    (statistic, two-sided p-value, mean_loss_differential). The last value
    is the effect size: mean(|e1|) - mean(|e2|) in GBP, negative favours e1.
    """
    d = np.abs(e1) - np.abs(e2)
    n = len(d)
    d_bar = d.mean()
    gamma0 = np.mean((d - d_bar) ** 2)
    lrv = gamma0
    for k in range(1, h):
        gk = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        lrv += 2 * (1 - k / h) * gk
    dm = d_bar / np.sqrt(lrv / n)
    p = 2 * stats.norm.sf(abs(dm))
    return dm, p, d_bar


# ---- ROLLING LEAR -------------------------------------------------

def run_lear(df: pd.DataFrame, features: list[str], horizon: int,
             calib_days: int = CALIB_DAYS, max_days: int | None = None) -> pd.DataFrame:
    """Daily refit on a rolling window, forecast every SP of the test day.

    The gap between the calibration window (ends at D-1) and the target day D
    already enforces the horizon: no feature from day D is used, so a single
    fit produces the whole day's forecast. Horizon controls only which
    features are admissible (see admissible_features).

    max_days truncates the test period to its first N days for a fast
    tracking smoke test; leave None for the real evaluation run.
    """
    dates = df["settlementDate"].sort_values().unique()
    test_start = dates[-1] - pd.DateOffset(years=TEST_YEARS)
    test_dates = dates[dates > test_start]
    if max_days is not None:
        test_dates = test_dates[:max_days]

    print(f"Horizon h={horizon}, {len(features)} admissible features")
    print(f"Test period: {test_dates[0].date()} to {test_dates[-1].date()} "
          f"({len(test_dates)} days)")

    preds = []
    t0 = time.time()
    for i, day in enumerate(test_dates):
        calib_start = day - pd.Timedelta(days=calib_days)
        train = df[(df["settlementDate"] >= calib_start)
                   & (df["settlementDate"] < day)]
        test = df[df["settlementDate"] == day]
        if test.empty or len(train) < 1000:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train[features])
        X_test = scaler.transform(test[features])

        # Drop exactly-duplicated columns. Under single pricing SBP == SSP, so
        # systemSellPrice_lag* equals systemBuyPrice_lag*; perfectly collinear
        # columns crash LassoLarsIC's LARS path (shape mismatch in min_pos).
        _, keep = np.unique(np.round(X_train, 10), axis=1, return_index=True)
        keep = np.sort(keep)
        X_train = X_train[:, keep]
        X_test = X_test[:, keep]

        # variance-stabilising transform: arcsinh of (y - median) / MAD
        y_raw = train[TARGET].to_numpy()
        med = np.median(y_raw)
        mad = np.median(np.abs(y_raw - med))
        y_train = np.arcsinh((y_raw - med) / mad)

        model = LassoLarsIC(criterion="aic")
        model.fit(X_train, y_train)

        y_hat_t = model.predict(X_test)
        # never extrapolate beyond the extremes seen in calibration
        y_hat_t = np.clip(y_hat_t, y_train.min(), y_train.max())
        y_hat = np.sinh(y_hat_t) * mad + med

        out = test[["settlementDate", "settlementPeriod", TARGET]].copy()
        out["pred_lear"] = y_hat
        preds.append(out)

        if (i + 1) % 50 == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(test_dates)} days "
                  f"({rate:.2f} s/day, ~{rate * (len(test_dates) - i - 1) / 60:.0f} min left)",
                  flush=True)

    return pd.concat(preds, ignore_index=True)


# ---- EVALUATION ---------------------------------------------------

def _metrics_block(y, models, mae_ref_name):
    ref = np.mean(np.abs(y - models[mae_ref_name]))
    rows = []
    for name, y_hat in models.items():
        err = y - y_hat
        rows.append({
            "model": name,
            "MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            f"rMAE_vs_{mae_ref_name}": np.mean(np.abs(err)) / ref,
        })
    return pd.DataFrame(rows)


def evaluate(preds: pd.DataFrame, horizon: int,
             model_name: str = "lear", pred_col: str = "pred_lear"
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shared evaluation for any model that writes predictions to pred_col.

    model_name/pred_col let script 06 (XGBoost) and script 07 (LSTM) reuse
    this exact evaluation without duplicating the metric definitions; LEAR
    keeps calling it with the original defaults so its own behaviour is
    unchanged.

    Returns (metrics, dm_results). dm_results is a DataFrame of the
    per-benchmark DM statistic/p-value/effect size already computed below
    (for MLflow logging, see mlflow_utils.py); the printed report is
    unchanged.
    """
    preds = preds.dropna(subset=["bench_lag1", "bench_lag48", "bench_lag336"])
    y = preds[TARGET].to_numpy()

    # naive_lag1 is only a valid benchmark one-step-ahead. At day-ahead it is
    # not admissible (uses same-day data), and its daily aggregate telescopes
    # to ~today's own total, so it is excluded for h > 1.
    bench_map = {"naive_lag1": "bench_lag1", "naive_lag48": "bench_lag48",
                 "naive_lag336": "bench_lag336"}
    if horizon > 1:
        bench_map.pop("naive_lag1")
    models = {model_name: preds[pred_col].to_numpy()}
    models.update({k: preds[v].to_numpy() for k, v in bench_map.items()})

    # per-SP
    per_sp = _metrics_block(y, models, "naive_lag48")
    per_sp.insert(0, "level", "per_SP")

    # daily aggregate (GBP/day): the novelty target is aggregate cost
    agg = {"actual": (TARGET, "sum"), model_name: (pred_col, "sum")}
    agg.update({k: (v, "sum") for k, v in bench_map.items()})
    daily = preds.groupby("settlementDate").agg(**agg)
    yd = daily["actual"].to_numpy()
    models_d = {k: daily[k].to_numpy() for k in models}
    per_day = _metrics_block(yd, models_d, "naive_lag48")
    per_day.insert(0, "level", "per_day")

    metrics = pd.concat([per_sp, per_day], ignore_index=True)

    # spike-conditional MAE (top-decile actual-cost SPs)
    thr = np.quantile(y, SPIKE_QUANTILE)
    spike = y >= thr
    print(f"\n--- Spike-conditional MAE (top {round((1 - SPIKE_QUANTILE) * 100)}%"
          f" of SPs, actual >= £{thr:,.0f}) ---")
    for name, y_hat in models.items():
        mae_s = np.mean(np.abs(y[spike] - y_hat[spike]))
        print(f"  {name:13s}: £{mae_s:,.0f}")

    print(f"\n--- Out-of-sample metrics (h={horizon}) ---")
    print(metrics.to_string(index=False,
                            float_format=lambda v: f"{v:,.3f}"))

    # DM with effect size + Bonferroni guard over the pairwise comparisons
    e_model = y - models[model_name]
    benches = [b for b in models if b != model_name]
    alpha = 0.05 / len(benches)
    nw_lag = max(horizon, 1)
    print(f"\n--- Diebold-Mariano, per-SP (NW lag={nw_lag}, "
          f"n={len(y):,}, Bonferroni alpha={alpha:.4f}) ---")
    print(f"  negative DM / negative loss-diff = {model_name} better; "
          "p is near-zero at this n, judge on the effect size")
    dm_rows = []
    for bench in benches:
        dm, p, dbar = diebold_mariano(e_model, y - models[bench], h=nw_lag)
        verdict = f"{model_name} better" if dbar < 0 else "benchmark better"
        sig = "sig" if p < alpha else "ns"
        print(f"  {model_name} vs {bench:13s}: DM={dm:7.2f}  p={p:.1e} ({sig})  "
              f"mean loss diff=£{dbar:,.0f}/SP  ({verdict})")
        dm_rows.append({"benchmark": bench, "dm_statistic": dm, "p_value": p,
                         "mean_loss_diff": dbar, "significant": sig == "sig"})
    dm_results = pd.DataFrame(dm_rows)

    return metrics, dm_results


# ---- MAIN ---------------------------------------------------------

def run(horizon: int, calib_days: int = CALIB_DAYS, max_days: int | None = None,
        storage: str = "parquet", output_tag: str | None = None):
    df = load_features() if storage == "arcticdb" else pd.read_parquet(PROC / f"features{FEATURES_TAG}.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    features = admissible_features(df, horizon)
    print(f"Loaded {len(df)} rows from {storage}, calib window {calib_days} days")

    params = {"horizon": horizon, "calib_days": calib_days,
              "test_years": TEST_YEARS, "n_features": len(features),
              "spike_quantile": SPIKE_QUANTILE, "max_days": max_days}
    with mlflow_utils.tracked_run("lear", params):
        preds = run_lear(df, features, horizon, calib_days, max_days)
        preds = add_benchmarks(preds, df)

        suffix = f"h{horizon}" if calib_days == CALIB_DAYS else f"h{horizon}_c{calib_days}"
        if max_days is not None:
            suffix += f"_smoke{max_days}"
        if output_tag:
            suffix += f"_{output_tag}"
        suffix += FEATURES_TAG
        pred_path = PROC / f"predictions_lear_{suffix}.parquet"
        preds.to_parquet(pred_path, index=False)
        print(f"\nSaved {len(preds)} predictions to {pred_path}")

        metrics, dm_results = evaluate(preds, horizon)
        met_path = RESULTS / f"05_lear_metrics_{suffix}.csv"
        metrics.to_csv(met_path, index=False)
        print(f"Saved metrics to {met_path}")

        mlflow_utils.log_eval_results(metrics, dm_results)
        mlflow_utils.log_output_files([pred_path, met_path])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=48,
                    choices=[1, 48],
                    help="1 = one-step-ahead, 48 = day-ahead (default)")
    ap.add_argument("--calib", type=int, default=CALIB_DAYS,
                    help="rolling calibration window in days "
                         "(sensitivity sweep, default 730)")
    ap.add_argument("--max-days", type=int, default=None,
                    help="smoke test: use only the first N test days")
    ap.add_argument("--storage", choices=["parquet", "arcticdb"], default="parquet",
                    help="feature-table storage backend (default: parquet)")
    ap.add_argument("--output-tag", help="suffix for output files")
    args = ap.parse_args()
    run(args.horizon, args.calib, args.max_days, args.storage, args.output_tag)
