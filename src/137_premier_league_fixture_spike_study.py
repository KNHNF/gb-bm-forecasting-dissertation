"""Exploratory settlement-period study of Premier League scheduled-break windows.

This is not a forecasting feature experiment. Fixture-time provenance is not
yet sufficient to prove historical h=48 availability, and the source does not
identify broadcast audience. It measures whether a signal exists before a
separate development-only warning-model test is considered.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TARGET = "approx_cost_gbp"
CALIBRATION_DAYS = 730


def settlement_start_utc(dates: pd.Series, periods: pd.Series) -> pd.Series:
    local_start = pd.to_datetime(dates).dt.tz_localize("Europe/London", ambiguous="raise", nonexistent="shift_forward")
    return local_start + pd.to_timedelta((periods.astype(int) - 1) * 30, unit="m")


def scheduled_break_windows(fixtures: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, fixture in fixtures.iterrows():
        for event_type, offset in (("half_time", 45), ("full_time", 105)):
            start = fixture["kickoff_utc"] + pd.Timedelta(minutes=offset)
            records.append({"event_type": event_type, "window_start_utc": start, "window_end_utc": start + pd.Timedelta(minutes=30)})
    return pd.DataFrame(records)


def mark_event_windows(frame: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["is_fixture_break_window"] = False
    out["event_count"] = 0
    for window in windows.itertuples(index=False):
        mask = (out["settlement_start_utc"] >= window.window_start_utc) & (out["settlement_start_utc"] < window.window_end_utc)
        out.loc[mask, "is_fixture_break_window"] = True
        out.loc[mask, "event_count"] += 1
    return out


def add_rolling_spike_labels(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values(["settlementDate", "settlementPeriod"]).copy()
    thresholds = {}
    for date in out["settlementDate"].drop_duplicates():
        history = out.loc[
            (out["settlementDate"] < date) &
            (out["settlementDate"] >= date - pd.Timedelta(days=CALIBRATION_DAYS)) &
            (out[TARGET] > 0), TARGET
        ]
        thresholds[date] = history.quantile(0.95) if len(history) else np.nan
    out["rolling_spike_threshold_gbp"] = out["settlementDate"].map(thresholds)
    out["is_rolling_proxy_spike"] = out[TARGET] >= out["rolling_spike_threshold_gbp"]
    return out.loc[out["rolling_spike_threshold_gbp"].notna()].copy()


def compare_event_and_matched_control(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["weekday"] = work["settlementDate"].dt.dayofweek
    event = work.loc[work["is_fixture_break_window"]]
    control = work.loc[~work["is_fixture_break_window"]]
    strata = ["settlementPeriod", "weekday"]
    control_rates = control.groupby(strata).agg(
        control_n=(TARGET, "size"),
        control_spike_rate=("is_rolling_proxy_spike", "mean"),
        control_mean_proxy_cost_gbp=(TARGET, "mean"),
    ).reset_index()
    event_counts = event.groupby(strata).size().rename("event_n").reset_index()
    matched = event_counts.merge(control_rates, on=strata, how="inner", validate="one_to_one")
    if len(matched) != len(event_counts):
        raise ValueError("an event window has no same-period, same-weekday control")
    weights = matched["event_n"] / matched["event_n"].sum()
    return pd.DataFrame([
        {
            "group": "fixture_break_window",
            "n_settlement_periods": len(event),
            "spike_count": int(event["is_rolling_proxy_spike"].sum()),
            "spike_rate": event["is_rolling_proxy_spike"].mean(),
            "mean_proxy_cost_gbp": event[TARGET].mean(),
        },
        {
            "group": "same_period_weekday_control",
            "n_settlement_periods": len(event),
            "spike_count": np.nan,
            "spike_rate": float((matched["control_spike_rate"] * weights).sum()),
            "mean_proxy_cost_gbp": float((matched["control_mean_proxy_cost_gbp"] * weights).sum()),
        },
    ])


def main() -> None:
    features = pd.read_parquet(PROC / "features.parquet")
    fixtures = pd.read_parquet(PROC / "premier_league_fixture_times_exploratory.parquet")
    frame = features[["settlementDate", "settlementPeriod", TARGET]].dropna().copy()
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    frame["settlement_start_utc"] = settlement_start_utc(frame["settlementDate"], frame["settlementPeriod"])
    marked = mark_event_windows(frame, scheduled_break_windows(fixtures))
    labelled = add_rolling_spike_labels(marked)
    result = compare_event_and_matched_control(labelled)
    result.to_csv(RESULTS / "137_premier_league_fixture_spike_study.csv", index=False)
    labelled.loc[labelled["is_fixture_break_window"], ["settlementDate", "settlementPeriod", "settlement_start_utc", TARGET, "rolling_spike_threshold_gbp", "is_rolling_proxy_spike", "event_count"]].to_csv(RESULTS / "137_premier_league_fixture_event_periods.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.6f}"))


if __name__ == "__main__":
    main()
