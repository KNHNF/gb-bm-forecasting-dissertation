"""Regime-conditional CQR (Mondrian conformal prediction, Vovk et al.,
group-conditional split conformal), a direct fix for the asymmetric
coverage src/122 found: pooled CQR achieved 95.5% coverage in the
low-cost regime but only 82.7% in the high-cost regime, because a
single pooled calibration quantile cannot correct for a systematic
difference in nonconformity between the two regimes.

Fix: calibrate the conformal correction SEPARATELY within each regime
(the "Mondrian" category is the test day's own filtered, lagged regime
membership), instead of one pooled quantile across all calibration
days regardless of regime. Each test day's correction uses only
calibration days from its own regime.

Same daily-aggregate quantile-regression base as src/122 (reused via
import, not reimplemented), only the calibration step changes.

If this closes the coverage gap, it is a real, positive, citable fix
building on a real diagnosis, not the diagnosis alone. If it does not
close the gap (a real possibility, e.g. if the low-regime calibration
subset is too thin some windows to correct reliably), report that
honestly too.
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
MIN_REGIME_CALIB = 15  # minimum calibration days in a regime before trusting a regime-specific correction


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    print(f"Daily sample: {len(daily):,} days, regime classes: "
          f"{daily['regime_class'].value_counts().to_dict()}")

    dates = daily["settlementDate"]
    test_start_date = dates.iloc[-1] - pd.DateOffset(years=lear.TEST_YEARS)
    test_dates = dates[dates > test_start_date].to_numpy()

    rows = []
    n_fallback_pooled = 0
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
            # Too few same-regime calibration days this window, fall back
            # to the pooled quantile (src/122's approach) rather than a
            # noisy regime-specific one.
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
            "q_correction": q_correction,
            "n_regime_calib": len(regime_scores),
            "used_pooled_fallback": len(regime_scores) < MIN_REGIME_CALIB,
        })

        if index % 50 == 0:
            rate = (time.time() - started) / index
            print(f"{index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left", flush=True)

    out = pd.DataFrame(rows)
    out["covered"] = (out["actual"] >= out["mondrian_lo"]) & (out["actual"] <= out["mondrian_hi"])
    out["width"] = out["mondrian_hi"] - out["mondrian_lo"]

    print(f"\n--- Mondrian (regime-conditional) CQR coverage, {len(out)} test days, nominal {1-ALPHA:.0%} ---")
    print(f"Overall: {out['covered'].mean():.1%} coverage, mean width GBP {out['width'].mean():,.0f}/day")
    print(f"Fell back to pooled calibration: {n_fallback_pooled}/{len(out)} days "
          f"(fewer than {MIN_REGIME_CALIB} same-regime calibration days that window)")

    for r in sorted(out["regime_class"].unique()):
        sub = out[out["regime_class"] == r]
        print(f"  Regime {r}: {len(sub)} days, coverage {sub['covered'].mean():.1%}, "
              f"mean width GBP {sub['width'].mean():,.0f}/day")

    out.to_csv(RESULTS / "123_mondrian_cqr_daily_intervals.csv", index=False)
    print(f"\nSaved results/123_mondrian_cqr_daily_intervals.csv")


if __name__ == "__main__":
    main()
