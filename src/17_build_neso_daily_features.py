"""Create the separate leakage-checked daily feature table for NESO cost."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TARGET = PROC / "neso_daily_target.parquet"
WIND = PROC / "neso_day_ahead_wind_ex_ante.parquet"
AVAILABILITY = PROC / "features_sensitivity_avail.parquet"
OUT = PROC / "neso_daily_features.parquet"
AUDIT = RESULTS / "17_neso_daily_feature_audit.csv"


def daily_availability(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["settlementDate", "avail_sum"]].dropna().copy()
    out["settlementDate"] = pd.to_datetime(out["settlementDate"])
    if (out.groupby("settlementDate")["avail_sum"].nunique() > 1).any():
        raise ValueError("availability is not constant within a settlement date")
    return out.drop_duplicates("settlementDate").rename(columns={
        "settlementDate": "date", "avail_sum": "availability_total_mw",
    })


def build_features(target: pd.DataFrame, wind: pd.DataFrame, availability: pd.DataFrame) -> pd.DataFrame:
    base = target.loc[target["is_complete_settlement_day"]].copy()
    base["date"] = pd.to_datetime(base["date"])
    base = base.sort_values("date")
    base["cost_lag1_gbp"] = base["neso_daily_cost_gbp"].shift(1)
    base["cost_lag7_gbp"] = base["neso_daily_cost_gbp"].shift(7)
    base.loc[base["date"].diff().dt.days.ne(1), "cost_lag1_gbp"] = np.nan
    base.loc[base["date"].diff(7).dt.days.ne(7), "cost_lag7_gbp"] = np.nan
    base["day_of_week"] = base["date"].dt.dayofweek
    base["month_sin"] = np.sin(2 * np.pi * base["date"].dt.month / 12)
    base["month_cos"] = np.cos(2 * np.pi * base["date"].dt.month / 12)
    wind = wind.loc[wind["is_complete_settlement_day"]].drop(columns=["is_complete_settlement_day"])
    out = base.merge(wind, on="date", how="left").merge(availability, on="date", how="left")
    required = ["cost_lag1_gbp", "cost_lag7_gbp", "wind_forecast_mean_mw", "availability_total_mw"]
    out["is_feature_complete"] = out[required].notna().all(axis=1)
    return out


def main() -> None:
    daily = build_features(
        pd.read_parquet(TARGET),
        pd.read_parquet(WIND),
        daily_availability(pd.read_parquet(AVAILABILITY)),
    )
    daily.to_parquet(OUT, index=False)
    usable = daily.loc[daily["is_feature_complete"]]
    audit = pd.DataFrame([{
        "target_complete_days": int(daily["is_complete_settlement_day"].sum()),
        "feature_complete_days": len(usable),
        "feature_date_min": usable["date"].min().date().isoformat(),
        "feature_date_max": usable["date"].max().date().isoformat(),
        "availability_start": daily.loc[daily["availability_total_mw"].notna(), "date"].min().date().isoformat(),
        "wind_start": daily.loc[daily["wind_forecast_mean_mw"].notna(), "date"].min().date().isoformat(),
    }])
    audit.to_csv(AUDIT, index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
