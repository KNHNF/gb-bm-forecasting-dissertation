"""ETYS boundary B6 (Scotland-England) transfer capability h=48 sensitivity.

B6 is the denominator of the same wind-vs-transmission-capacity mechanism
already tested on the numerator side in src/115 (cumulative installed wind
capacity, DESNZ REPD), which FAILED as an h=48 feature there (significantly
WORSE, both levels: per-SP DM=-5.50 p=3.73e-8, per-day DM=-2.56 p=0.0105).
This script is a genuine open question, not a guaranteed repeat of that
result: it is the transmission-capacity side of the mechanism, not the
generation-capacity side. All six annual editions 2019-2024 were recovered
(src/118), no missing years.

Admissibility: ETYS boundary capability is an annual step series, published
once a year (mostly autumn/winter, except the 2023 edition which was
brought forward to late August). Each year's figure is treated as known
and admissible for h=48 from that edition's OWN published date onward (per
src/118's published_date column), forward-filled until the next edition's
published date. It must NOT leak backwards into dates before its own
publication. Unlike src/115's conservative 90-day lag (chosen because
commissioning dates are gradually revealed over months), boundary
capability is a discrete planning fact that is public in full on the day
NESO publishes the ETYS document, so no extra lag beyond the publication
date itself is added. Any settlement date before the first available
edition's (2019) published date receives no feature value and is dropped
via the same dropna pattern as every prior sensitivity in this repository.
The forward-fill code below also defensively caps how far any single
edition's value can be carried (guards against silently propagating a
stale figure indefinitely if a future edition is ever missing again), not
currently triggered since every edition 2019-2024 is present.

This is a SENSITIVITY file, not a change to the headline features.parquet
build. Same h=48 XGBoost rolling-refit pattern as src/108/115: DM tests at
per-SP and per-day level, metrics/DM to results/, predictions to
data/processed/, all with the 119_ prefix.

Inputs:  data/processed/features.parquet,
         data/processed/etys_b6_capability_2019-2024.csv
Outputs: data/processed/predictions_etys_b6_h48_full.parquet
         results/119_etys_b6_h48_full_metrics.csv
         results/119_etys_b6_h48_full_dm.csv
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
RESULTS.mkdir(parents=True, exist_ok=True)

B6_FEATURES = ["b6_capability_mw"]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_admissible_b6_series(min_date: pd.Timestamp, max_date: pd.Timestamp) -> pd.DataFrame:
    """Forward-fill each edition's b6_capability_mw from its own published_date
    to the next edition's published_date. Dates before the first edition's
    publication get no value (dropped downstream via dropna). A defensive cap
    (600 days) stops a value being carried indefinitely if a future edition is
    ever missing from src/118's output; not currently triggered, since all six
    editions 2019-2024 are present and no real gap exceeds ~1 year."""
    cap = pd.read_csv(PROC / "etys_b6_capability_2019-2024.csv")
    cap["published_date"] = pd.to_datetime(cap["published_date"])
    cap = cap.sort_values("published_date").reset_index(drop=True)

    calendar = pd.DataFrame({"settlementDate": pd.date_range(min_date, max_date, freq="D")})
    calendar["b6_capability_mw"] = np.nan

    known_editions = cap[["published_date", "b6_capability_mw", "year"]].to_dict("records")
    for i, row in enumerate(known_editions):
        start = row["published_date"]
        if i + 1 < len(known_editions):
            next_start = known_editions[i + 1]["published_date"]
            edition_gap_days = (next_start - start).days
            end = next_start if edition_gap_days <= 600 else start + pd.Timedelta(days=600)
        else:
            end = max_date + pd.Timedelta(days=1)
        mask = (calendar.settlementDate >= start) & (calendar.settlementDate < end)
        calendar.loc[mask, "b6_capability_mw"] = row["b6_capability_mw"]

    return calendar


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    base["settlementDate"] = pd.to_datetime(base["settlementDate"])

    b6 = build_admissible_b6_series(base.settlementDate.min(), base.settlementDate.max())
    print(f"B6 admissible daily series: {b6['b6_capability_mw'].notna().sum():,} / {len(b6):,} days covered "
          f"(only gap is before the 2019 edition's own publication date, by design)")

    df = base.merge(b6, on="settlementDate", how="inner")
    baseline_features = lear.admissible_features(df, 48)
    df = df.dropna(subset=baseline_features + B6_FEATURES + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)

    print(f"Matched sample: {len(df):,} SP rows, {df['settlementDate'].nunique():,} days, "
          f"{df['settlementDate'].min().date()} to {df['settlementDate'].max().date()}")

    dates = df.settlementDate.sort_values().unique()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    if len(test_dates) == 0:
        raise SystemExit(
            "No test-period dates survive the admissible B6 coverage. The headline "
            "test window likely falls entirely inside a missing-edition gap; this is "
            "a genuine finding (insufficient historical coverage), not a bug -- do not "
            "force a result, report the gap instead."
        )

    outputs = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue
        for name, features in (("baseline", baseline_features), ("b6", baseline_features + B6_FEATURES)):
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
            actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), b6=("b6", "sum")
        ).reset_index(), "actual"),
    ):
        y = frame[target].to_numpy()
        for name in ("baseline", "b6"):
            error = y - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)),
                         "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(y)})

    actual = pivot[lear.TARGET].to_numpy()
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), baseline=("baseline", "sum"), b6=("b6", "sum"))
    dm_sp = lear.diebold_mariano(actual - pivot.baseline.to_numpy(), actual - pivot.b6.to_numpy(), h=48)
    dm_day = lear.diebold_mariano(daily.actual.to_numpy() - daily.baseline.to_numpy(),
                                   daily.actual.to_numpy() - daily.b6.to_numpy(), h=1)
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame([
        {"level": "per_SP", "comparison": "baseline_vs_b6", "dm_statistic": dm_sp[0],
         "p_value": dm_sp[1], "mean_absolute_loss_difference": dm_sp[2], "n": len(pivot), "newey_west_horizon": 48},
        {"level": "per_day", "comparison": "baseline_vs_b6", "dm_statistic": dm_day[0],
         "p_value": dm_day[1], "mean_absolute_loss_difference": dm_day[2], "n": len(daily), "newey_west_horizon": 1},
    ])
    predictions.to_parquet(PROC / "predictions_etys_b6_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "119_etys_b6_h48_full_metrics.csv", index=False)
    dm.to_csv(RESULTS / "119_etys_b6_h48_full_dm.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
