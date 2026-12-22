"""Conformalised Quantile Regression (CQR, Romano, Patterson and Candes
2019) for daily-aggregate GB BM cost prediction intervals, item 3 on the
Future Work list and the single biggest publication-readiness gap
flagged since early in the project (never built until now, only a
static split-conformal smoke test existed, src/11b, which was found
under-calibrated: nominal 90% coverage achieved only 83.3% on a 90-day
disjoint test).

Why CQR over static split-conformal: split-conformal (src/11b) adds a
FIXED symmetric half-width to every day's point forecast, which cannot
adapt to the seasonal/regime volatility clustering this dissertation
has independently confirmed six separate ways (STL, Markov, ruptures,
quarterly stability, availability-sensitivity seasonal split, and the
deseasonalised break test). CQR instead learns lower/upper QUANTILE
models directly (rolling-refit XGBoost with pinball/quantile loss), so
the raw interval width already varies day to day, then conformalises
the residual quantile miscoverage on a held-out calibration slice for a
finite-sample coverage guarantee under exchangeability.

Design, at DAILY aggregate level, not settlement-period: summing 48
correlated within-day SP quantiles is not the same as the quantile of
their sum (a well-known limitation, stated in src/11b's own notes), so
this fits the quantile models directly on daily-aggregated target and
features, avoiding that problem entirely rather than working around it.

Evaluation: full test-period rolling coverage (not a single 90-day
smoke), plus a genuine bonus check this session's own regime diagnostic
makes possible: does empirical coverage differ between the low-cost and
high-cost Markov regimes (src/92/src/101), a real test of whether the
interval is honestly calibrated across the market conditions that
matter, not just on average.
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

ALPHA = 0.10  # nominal 90% interval
Q_LO, Q_HI = ALPHA / 2, 1 - ALPHA / 2  # 0.05, 0.95
CALIB_FRACTION = 0.3  # fraction of each rolling training window held out for conformal calibration


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_daily(df: pd.DataFrame, features: list, target: str) -> pd.DataFrame:
    agg = {target: (target, "sum")}
    agg.update({f: (f, "mean") for f in features})
    daily = df.groupby("settlementDate").agg(**agg).reset_index()
    return daily.sort_values("settlementDate").reset_index(drop=True)


def fit_quantile_model(X, y, quantile: float) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="reg:quantileerror", quantile_alpha=quantile,
        random_state=42, n_jobs=-1,
    )
    model.fit(X, y)
    return model


def main(horizon: int = 48) -> None:
    lear = load("05_lear_baseline.py", "lear")
    features = None

    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    features = lear.admissible_features(base, horizon)
    target = lear.TARGET

    daily = build_daily(base.dropna(subset=features + [target]), features, target)
    print(f"Daily sample: {len(daily):,} days, {daily['settlementDate'].min().date()} "
          f"to {daily['settlementDate'].max().date()}")

    dates = daily["settlementDate"]
    test_start_date = dates.iloc[-1] - pd.DateOffset(years=lear.TEST_YEARS)
    test_dates = dates[dates > test_start_date].to_numpy()

    rows = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        window_end = day
        window_start = window_end - pd.Timedelta(days=lear.CALIB_DAYS)
        window = daily[(daily.settlementDate >= window_start) & (daily.settlementDate < window_end)]
        test_row = daily[daily.settlementDate == day]
        if len(window) < 200 or test_row.empty:
            continue

        n_calib = max(30, int(len(window) * CALIB_FRACTION))
        train = window.iloc[:-n_calib]
        calib = window.iloc[-n_calib:]

        lo_model = fit_quantile_model(train[features].to_numpy(), train[target].to_numpy(), Q_LO)
        hi_model = fit_quantile_model(train[features].to_numpy(), train[target].to_numpy(), Q_HI)

        calib_lo = lo_model.predict(calib[features].to_numpy())
        calib_hi = hi_model.predict(calib[features].to_numpy())
        calib_y = calib[target].to_numpy()
        # CQR nonconformity score (Romano et al. 2019, eq. 1)
        nonconformity = np.maximum(calib_lo - calib_y, calib_y - calib_hi)
        q_level = min(np.ceil((1 - ALPHA) * (len(calib) + 1)) / len(calib), 1.0)
        q_correction = float(np.quantile(nonconformity, q_level))

        test_X = test_row[features].to_numpy()
        raw_lo = float(lo_model.predict(test_X)[0])
        raw_hi = float(hi_model.predict(test_X)[0])
        cqr_lo = raw_lo - q_correction
        cqr_hi = raw_hi + q_correction

        rows.append({
            "settlementDate": day,
            "actual": float(test_row[target].iloc[0]),
            "raw_lo": raw_lo, "raw_hi": raw_hi,
            "cqr_lo": cqr_lo, "cqr_hi": cqr_hi,
            "q_correction": q_correction,
            "n_calib": len(calib), "n_train": len(train),
        })

        if index % 50 == 0:
            rate = (time.time() - started) / index
            print(f"{index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left", flush=True)

    out = pd.DataFrame(rows)
    out["covered_raw"] = (out["actual"] >= out["raw_lo"]) & (out["actual"] <= out["raw_hi"])
    out["covered_cqr"] = (out["actual"] >= out["cqr_lo"]) & (out["actual"] <= out["cqr_hi"])
    out["width_raw"] = out["raw_hi"] - out["raw_lo"]
    out["width_cqr"] = out["cqr_hi"] - out["cqr_lo"]

    print(f"\n--- Coverage, {len(out)} test days, nominal {1-ALPHA:.0%} ---")
    print(f"Raw quantile regression (no conformal correction): {out['covered_raw'].mean():.1%} coverage, "
          f"mean width GBP {out['width_raw'].mean():,.0f}/day")
    print(f"CQR (conformalised): {out['covered_cqr'].mean():.1%} coverage, "
          f"mean width GBP {out['width_cqr'].mean():,.0f}/day")

    # Bonus: coverage split by regime, using src/92's saved daily regime
    # classification if available.
    regime_path = RESULTS / "92_markov_regime_daily.csv"
    if regime_path.exists():
        regime = pd.read_csv(regime_path, parse_dates=["date"])
        merged = out.merge(regime[["date", "regime"]], left_on="settlementDate", right_on="date", how="inner")
        print(f"\n--- CQR coverage by Markov regime, {len(merged)} matched days ---")
        for r in sorted(merged["regime"].unique()):
            sub = merged[merged["regime"] == r]
            print(f"  Regime {r}: {len(sub)} days, coverage {sub['covered_cqr'].mean():.1%}, "
                  f"mean width GBP {sub['width_cqr'].mean():,.0f}/day")

    out.to_csv(RESULTS / "122_cqr_daily_intervals.csv", index=False)
    print(f"\nSaved results/122_cqr_daily_intervals.csv")


if __name__ == "__main__":
    main()
