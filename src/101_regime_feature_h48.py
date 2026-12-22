"""Regime-aware h=48 sensitivity, the natural next step from the Markov
regime-switching diagnostic (src/92): does knowing which cost regime the
market was in help forecast tomorrow's cost.

Admissibility: src/92 used statsmodels' SMOOTHED marginal probabilities,
a two-sided quantity that uses the whole sample (including future days)
to estimate P(regime | all data). That is a valid diagnostic but not a
valid day-ahead forecasting feature. This script instead refits the same
2-regime MarkovRegression once on the full daily series (parameters only,
same limitation any regime-switching feature study has: the regime means/
variances/transition matrix are estimated once, not re-estimated forward-
only) and takes the FILTERED marginal probability, a one-sided quantity
that at day t only uses data up to and including day t. Lagged by one day
before being merged in, so the feature value used to forecast day D is
P(high-cost regime | data through D-1), never touching day D or later.

Stated limitation, not hidden: the model's own PARAMETERS (regime means,
variances, transition probabilities) are fit once on the full 2019-2026
sample, which is itself a mild form of look-ahead at the parameter-
estimation level, distinct from the feature-value level which is properly
one-sided. A fully rolling re-estimation of the regime model itself
(refit alongside the daily XGBoost refit) would remove this, but is
expensive and out of scope here; flagged as future work if this feature
shows real value.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

REGIME_FEATURES = ["regime_prob_d1"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_lagged_regime_probability(base: pd.DataFrame) -> pd.DataFrame:
    daily = base.groupby("settlementDate")["approx_cost_gbp"].sum().sort_index()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range).interpolate(limit=3).dropna()

    med = daily.median()
    mad = (daily - med).abs().median()
    y = np.arcsinh((daily.to_numpy() - med) / mad)

    print(f"Fitting 2-regime Markov switching model, {len(y)} days, "
          f"{daily.index.min().date()} to {daily.index.max().date()}")
    model = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    result = model.fit()

    filtered = np.asarray(result.filtered_marginal_probabilities)
    out = pd.DataFrame({"settlementDate": daily.index, "regime_prob": filtered[:, 1]})
    out["settlementDate"] += pd.Timedelta(days=1)
    out = out.rename(columns={"regime_prob": "regime_prob_d1"})
    return out


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    regime = build_lagged_regime_probability(base)

    df = base.merge(regime, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + REGIME_FEATURES + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)

    print(f"Matched sample: {len(df):,} SP rows, {df['settlementDate'].nunique():,} days, "
          f"{df['settlementDate'].min().date()} to {df['settlementDate'].max().date()}")

    dates = df.settlementDate.sort_values().unique()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    outputs = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue
        for name, features in (("baseline", baseline_features), ("regime", baseline_features + REGIME_FEATURES)):
            model = XGBRegressor(**xgb.XGB_PARAMS)
            model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
            result = test[["settlementDate", "settlementPeriod", lear.TARGET]].copy()
            result["model"] = name
            result["prediction"] = model.predict(test[features].to_numpy())
            outputs.append(result)
        if index % 25 == 0:
            rate = (time.time() - started) / index
            print(f"{index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left", flush=True)

    predictions = pd.concat(outputs, ignore_index=True)
    pivot = predictions.pivot(index=["settlementDate", "settlementPeriod", lear.TARGET],
                               columns="model", values="prediction").reset_index()
    rows = []
    for level, frame, target in (
        ("per_SP", pivot, lear.TARGET),
        ("per_day", pivot.groupby("settlementDate").agg(
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), regime=("regime", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "regime"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    actual = pivot[lear.TARGET].to_numpy()
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), regime=("regime", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.regime.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.regime.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_regime", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_regime", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_regime_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "101_regime_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "101_regime_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
