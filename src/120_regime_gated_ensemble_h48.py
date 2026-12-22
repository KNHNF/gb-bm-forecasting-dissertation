"""Regime-gated ensemble, a genuinely new model architecture, not another
sensitivity feature test. src/101 already tested the regime probability
as a flat XGBoost feature and found it null (per-SP p=0.235, per-day
p=0.381). This is a different design: the regime probability SELECTS
which of two specialist models to trust, rather than being one more
column a single tree model has to learn to use.

Design:
  For each rolling test day, split the current training window into
  "low regime" and "high regime" subsets using the lagged, one-sided
  filtered regime probability (same construction as src/101, reused
  directly, not reimplemented: regime_prob_d1 < 0.5 vs >= 0.5). Fit two
  separate XGBoost models, one per subset, on the same admissible
  features as the baseline. Blend their predictions for the test day
  using that day's own regime probability as the mixing weight:
    pred = (1 - w) * low_regime_model_pred + w * high_regime_model_pred
  where w = regime_prob_d1 for the test day.

Stated limitation, same as src/101: the regime model's own parameters
were fit once on the full sample (a mild look-ahead at the parameter-
estimation level), the feature VALUE used at test time is properly
one-sided and lagged. A fully rolling re-estimation of the regime model
itself would remove this, out of scope here.

A real risk this design accepts openly: splitting the training window
in two roughly halves each specialist's own training sample size,
which could hurt accuracy on its own, independent of whether regime-
gating helps. The DM test below is the honest arbiter, not intuition.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MIN_SUBSET_ROWS = 500  # skip gating on a test day if either regime subset is too thin


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(horizon: int = 48) -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    regime_mod = load("101_regime_feature_h48.py", "regime_mod")

    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    regime = regime_mod.build_lagged_regime_probability(base)

    df = base.merge(regime, on="settlementDate", how="inner")
    features = lear.admissible_features(df, horizon)
    df = df.dropna(subset=features + ["regime_prob_d1", lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)

    print(f"Matched sample: {len(df):,} SP rows, {df['settlementDate'].nunique():,} days, "
          f"{df['settlementDate'].min().date()} to {df['settlementDate'].max().date()}")

    dates = df.settlementDate.sort_values().unique()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    outputs = []
    n_gated_skipped = 0
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue

        # Baseline: single model on the full training window, unchanged.
        baseline_model = XGBRegressor(**xgb.XGB_PARAMS)
        baseline_model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
        baseline_pred = baseline_model.predict(test[features].to_numpy())

        # Regime-gated: two specialist models, blended by the test day's
        # own regime probability.
        low_train = train[train["regime_prob_d1"] < 0.5]
        high_train = train[train["regime_prob_d1"] >= 0.5]
        w = float(test["regime_prob_d1"].iloc[0])

        if len(low_train) < MIN_SUBSET_ROWS or len(high_train) < MIN_SUBSET_ROWS:
            # Too thin to fit a specialist reliably this window, fall back
            # to the baseline prediction rather than a noisy specialist fit.
            gated_pred = baseline_pred
            n_gated_skipped += 1
        else:
            low_model = XGBRegressor(**xgb.XGB_PARAMS)
            low_model.fit(low_train[features].to_numpy(), low_train[lear.TARGET].to_numpy())
            high_model = XGBRegressor(**xgb.XGB_PARAMS)
            high_model.fit(high_train[features].to_numpy(), high_train[lear.TARGET].to_numpy())
            low_pred = low_model.predict(test[features].to_numpy())
            high_pred = high_model.predict(test[features].to_numpy())
            gated_pred = (1 - w) * low_pred + w * high_pred

        result = test[["settlementDate", "settlementPeriod", lear.TARGET]].copy()
        result["pred_baseline"] = baseline_pred
        result["pred_gated"] = gated_pred
        result["regime_weight"] = w
        outputs.append(result)

        if index % 25 == 0:
            rate = (time.time() - started) / index
            print(f"{index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left "
                  f"({n_gated_skipped} days fell back to baseline so far)", flush=True)

    predictions = pd.concat(outputs, ignore_index=True)
    print(f"\n{n_gated_skipped}/{len(predictions['settlementDate'].unique())} test days fell back to "
          f"baseline (a regime subset had under {MIN_SUBSET_ROWS} rows)")

    rows = []
    for level, frame, target in (
        ("per_SP", predictions, lear.TARGET),
        ("per_day", predictions.groupby("settlementDate").agg(
            actual=(lear.TARGET, "sum"), baseline=("pred_baseline", "sum"), gated=("pred_gated", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name, col in (("baseline", "pred_baseline" if level == "per_SP" else "baseline"),
                           ("gated", "pred_gated" if level == "per_SP" else "gated")):
            error = y - frame[col].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    actual = predictions[lear.TARGET].to_numpy()
    daily = predictions.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("pred_baseline", "sum"), gated=("pred_gated", "sum"))
    dm_sp = lear.diebold_mariano(actual - predictions.pred_baseline.to_numpy(),
                                  actual - predictions.pred_gated.to_numpy(), h=horizon)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.gated.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_gated", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(predictions), "newey_west_horizon": horizon},
        {"level": "per_day", "comparison": "baseline_vs_gated", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_regime_gated_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "120_regime_gated_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "120_regime_gated_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
