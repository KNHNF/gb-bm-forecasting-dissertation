"""Describe fixed daily spike-risk errors across pre-known calendar conditions."""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def last_sunday(year: int, month: int) -> pd.Timestamp:
    month_end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return month_end - pd.Timedelta(days=(month_end.dayofweek + 1) % 7)


def calendar_flags(dates: pd.Series) -> pd.DataFrame:
    index = pd.to_datetime(dates).dt.normalize()
    years = range(index.dt.year.min(), index.dt.year.max() + 1)
    uk_holidays = holidays.UnitedKingdom(years=years, subdiv="ENG")
    holiday_dates = pd.DatetimeIndex(uk_holidays.keys())
    names = index.map(uk_holidays.get)
    dst_dates = {
        last_sunday(year, month)
        for year in years
        for month in (3, 10)
    }
    return pd.DataFrame({
        "date": index,
        "is_bank_holiday": index.isin(holiday_dates),
        "is_christmas_window": ((index.dt.month == 12) & (index.dt.day >= 22)) |
            ((index.dt.month == 1) & (index.dt.day <= 2)),
        "is_easter_holiday": names.fillna("").str.contains("Good Friday|Easter Monday", regex=True),
        "is_dst_transition": index.isin(dst_dates),
        "is_weekend": index.dt.dayofweek >= 5,
        "is_winter": index.dt.month.isin([12, 1, 2]),
    })


def condition_table(frame: pd.DataFrame) -> pd.DataFrame:
    definitions = {
        "all_holdout_days": pd.Series(True, index=frame.index),
        "bank_holiday": frame["is_bank_holiday"],
        "christmas_window": frame["is_christmas_window"],
        "easter_holiday": frame["is_easter_holiday"],
        "dst_transition": frame["is_dst_transition"],
        "weekend": frame["is_weekend"],
        "winter": frame["is_winter"],
    }
    rows = []
    for condition, mask in definitions.items():
        subset = frame.loc[mask]
        spikes = subset["actual_spike"].astype(bool)
        alerts = subset["risk_alert_at_50pct"].astype(bool)
        true_positive = int((spikes & alerts).sum())
        rows.append({
            "condition": condition,
            "n_days": len(subset),
            "actual_spike_days": int(spikes.sum()),
            "spike_rate": spikes.mean() if len(subset) else np.nan,
            "mean_risk_probability": subset["risk_probability_xgb"].mean() if len(subset) else np.nan,
            "alert_days": int(alerts.sum()),
            "spikes_detected": true_positive,
            "conditional_recall": true_positive / spikes.sum() if spikes.sum() else np.nan,
            "mean_absolute_point_error_gbp": subset["absolute_point_error_gbp"].mean() if len(subset) else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    risk = pd.read_parquet(PROC / "neso_daily_risk_holdout.parquet")
    features = pd.read_parquet(PROC / "neso_daily_features.parquet")
    frame = risk.merge(
        features[["date", "neso_daily_cost_gbp"]], on="date", how="left", validate="one_to_one"
    ).merge(calendar_flags(risk["date"]), on="date", how="left", validate="one_to_one")
    frame["absolute_point_error_gbp"] = (frame["neso_daily_cost_gbp"] - frame["pred_xgb"]).abs()
    if frame.isna().any().any():
        raise ValueError("missing values after joining fixed risk outputs and calendar flags")
    table = condition_table(frame)
    table.to_csv(RESULTS / "135_neso_daily_spike_failure_atlas.csv", index=False)
    print(table.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))


if __name__ == "__main__":
    main()
