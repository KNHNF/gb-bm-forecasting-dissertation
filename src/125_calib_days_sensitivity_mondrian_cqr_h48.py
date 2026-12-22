"""Sensitivity of the Mondrian (regime-conditional) CQR result, src/123,
to CALIB_DAYS, the rolling training-plus-calibration window length.

Item 2 on the 18 Sept 2026 post-viva tightening list in
11-Publication-Gaps.md: the strongest closed result in the project
(src/123, confirmed out of sample by src/124) has only ever been run
with the project-wide default CALIB_DAYS=730 (2 years). A reviewer's
next question after "does it hold on a different period" (src/124) is
"does it depend on that specific window length". This reruns src/123's
exact calibration logic, unchanged, on the SAME test window (the
original 2024-2026 period) with CALIB_DAYS=365 (1 year) instead of 730,
a single parameter sweep, no new modelling.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

ALPHA = 0.10
Q_LO, Q_HI = ALPHA / 2, 1 - ALPHA / 2
CALIB_FRACTION = 0.3
MIN_REGIME_CALIB = 15
CALIB_DAYS_VARIANT = 365  # project default (src/123) is 730


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(daily: pd.DataFrame, features: list, target: str, test_years: float,
        calib_days: int, cqr_mod) -> pd.DataFrame:
    dates = daily["settlementDate"]
    test_start_date = dates.iloc[-1] - pd.DateOffset(years=test_years)
    test_dates = dates[dates > test_start_date].to_numpy()

    rows = []
    n_fallback_pooled = 0
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        window_end = day
        window_start = window_end - pd.Timedelta(days=calib_days)
        window = daily[(daily.settlementDate >= window_start) & (daily.settlementDate < window_end)]
        test_row = daily[daily.settlementDate == day]
        if len(window) < 200 or test_row.empty:
            continue

        n_calib = max(30, int(len(window) * CALIB_FRACTION))
        train = window.iloc[:-n_calib]
        calib = window.iloc[-n_calib:]

        lo_model = cqr_mod.fit_quantile_model(train[features].to_numpy(), train[target].to_numpy(), Q_LO)
        hi_model = cqr_mod.fit_quantile_model(train[features].to_numpy(), train[target].to_numpy(), Q_HI)

        calib_lo = lo_model.predict(calib[features].to_numpy())
        calib_hi = hi_model.predict(calib[features].to_numpy())
        calib_y = calib[target].to_numpy()
        nonconformity = np.maximum(calib_lo - calib_y, calib_y - calib_hi)
        calib_regime = calib["regime_class"].to_numpy()

        test_regime = int(test_row["regime_class"].iloc[0])
        regime_scores = nonconformity[calib_regime == test_regime]

        if len(regime_scores) >= MIN_REGIME_CALIB:
            scores_to_use = regime_scores
        else:
            scores_to_use = nonconformity
            n_fallback_pooled += 1

        q_level = min(np.ceil((1 - ALPHA) * (len(scores_to_use) + 1)) / len(scores_to_use), 1.0)
        q_correction = float(np.quantile(scores_to_use, q_level))

        test_X = test_row[features].to_numpy()
        raw_lo = float(lo_model.predict(test_X)[0])
        raw_hi = float(hi_model.predict(test_X)[0])

        rows.append({
            "settlementDate": day,
            "actual": float(test_row[target].iloc[0]),
            "regime_class": test_regime,
            "mondrian_lo": raw_lo - q_correction,
            "mondrian_hi": raw_hi + q_correction,
            "n_regime_calib": len(regime_scores),
            "used_pooled_fallback": len(regime_scores) < MIN_REGIME_CALIB,
        })

        if index % 50 == 0:
            rate = (time.time() - started) / index
            print(f"  {index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left", flush=True)

    out = pd.DataFrame(rows)
    out["covered"] = (out["actual"] >= out["mondrian_lo"]) & (out["actual"] <= out["mondrian_hi"])
    out["width"] = out["mondrian_hi"] - out["mondrian_lo"]
    out.attrs["n_fallback_pooled"] = n_fallback_pooled
    return out


def report(out: pd.DataFrame, label: str) -> None:
    print(f"\n--- {label}, {len(out)} test days, nominal {1-ALPHA:.0%} ---")
    print(f"Overall: {out['covered'].mean():.1%} coverage, mean width GBP {out['width'].mean():,.0f}/day")
    print(f"Fell back to pooled calibration: {out.attrs['n_fallback_pooled']}/{len(out)} days")
    for r in sorted(out["regime_class"].unique()):
        sub = out[out["regime_class"] == r]
        print(f"  Regime {r}: {len(sub)} days, coverage {sub['covered'].mean():.1%}, "
              f"mean width GBP {sub['width'].mean():,.0f}/day")


def main(horizon: int = 48) -> None:
    lear = load("05_lear_baseline.py", "lear")
    cqr_mod = load("122_conformal_quantile_intervals_h48.py", "cqr_mod")
    regime_mod = load("101_regime_feature_h48.py", "regime_mod")

    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])
    features = lear.admissible_features(base, horizon)
    target = lear.TARGET

    regime = regime_mod.build_lagged_regime_probability(base)
    daily_base = cqr_mod.build_daily(base.dropna(subset=features + [target]), features, target)
    daily = daily_base.merge(regime, on="settlementDate", how="inner")
    daily["regime_class"] = (daily["regime_prob_d1"] >= 0.5).astype(int)
    print(f"Daily sample: {len(daily):,} days, {daily['settlementDate'].min().date()} to "
          f"{daily['settlementDate'].max().date()}")

    print(f"\nRunning CALIB_DAYS={CALIB_DAYS_VARIANT} on the same test window as src/123 "
          f"(default CALIB_DAYS={lear.CALIB_DAYS})...")
    out_variant = run(daily, features, target, lear.TEST_YEARS, CALIB_DAYS_VARIANT, cqr_mod)
    report(out_variant, f"Mondrian CQR, CALIB_DAYS={CALIB_DAYS_VARIANT}")

    out_variant.to_csv(RESULTS / "125_calib_days_sensitivity_mondrian_cqr.csv", index=False)
    print(f"\nSaved results/125_calib_days_sensitivity_mondrian_cqr.csv")
    print(f"\nCompare against src/123's CALIB_DAYS=730 result (677 days): "
          f"87.7%/88.4% regime coverage, 88.2% overall, 0/677 fallback.")


if __name__ == "__main__":
    main()
