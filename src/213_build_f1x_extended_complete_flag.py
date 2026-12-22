"""F1x: extend the F1 daily feature table's completeness to ~Oct 2026 without leakage.

Why: F1 (src/17) needs the old wind forecast (ends 2026-04-23) and availability (ends 2026-06-29),
so is_feature_complete stopped on 2026-04-23 and the holdout started on 2025-01-29.
F1x keeps the original F1 files untouched and writes data/processed/f1x_daily_features.parquet
plus a meta JSON. Changes:
- NESO cost lags are date-based at 14 and 21 days, plus the mean over lags 14..20 (cost is published 9-15 days late).
  There are no lag-1 or lag-7 values.
- The core wind forecast is the earliest WINDFOR issue before the cut-off, from src/210 (wind_da_earliest_mw,
  as-of verified). It covers 2018-2026.
- The F1 wind/capacity/availability columns are carried over as OPTIONAL (NaN where absent),
  so they do not gate completeness.
- is_feature_complete_x = target present & cost_lag14 & cost_lag14_7d_mean & wind_da_earliest_mw.
cutoff_rule = headline_london_D0.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
OUT = PROC / "f1x_daily_features.parquet"
CUTOFF_RULE = "headline_london_D0"
OPTIONAL = ["wind_forecast_mean_mw", "wind_forecast_peak_mw", "wind_capacity_mean_mw", "availability_total_mw"]
COMPONENTS = ["neso_energy_imbalance_gbp", "neso_frequency_control_gbp", "neso_positive_reserve_gbp",
              "neso_constraints_gbp", "neso_negative_reserve_gbp", "neso_other_gbp"]


def lag_by_date(frame: pd.DataFrame, col: str, days: int) -> pd.Series:
    s = frame.set_index("date")[col]
    return frame["date"].map(s.rename(lambda d: d + pd.Timedelta(days=days)))


def lagged_mean(frame: pd.DataFrame, col: str, days: int, window: int = 7) -> pd.Series:
    roll = frame.set_index("date")[col].asfreq("D").rolling(window, min_periods=5).mean()
    return frame["date"].map(roll.rename(lambda d: d + pd.Timedelta(days=days)))


def build(f1: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    df = f1[["date", "neso_daily_cost_gbp"] + COMPONENTS + OPTIONAL].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col, stem in [("neso_daily_cost_gbp", "cost"), ("neso_constraints_gbp", "constraints")]:
        df[f"{stem}_lag14_gbp"] = lag_by_date(df, col, 14)
        df[f"{stem}_lag21_gbp"] = lag_by_date(df, col, 21)
        df[f"{stem}_lag14_7d_mean_gbp"] = lagged_mean(df, col, 14)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["dow_sin"] = (2 * 3.141592653589793 * df["day_of_week"] / 7).map(__import__("math").sin)
    df["dow_cos"] = (2 * 3.141592653589793 * df["day_of_week"] / 7).map(__import__("math").cos)
    df["month_sin"] = (2 * 3.141592653589793 * df["date"].dt.month / 12).map(__import__("math").sin)
    df["month_cos"] = (2 * 3.141592653589793 * df["date"].dt.month / 12).map(__import__("math").cos)
    w = wind.copy()
    used = w.dropna(subset=["wind_fc_available_at_utc"])
    assert (used["wind_fc_available_at_utc"] < used["cutoff_utc"]).all(), "wind forecast breaks as-of"
    w["date"] = pd.to_datetime(w["delivery_date"]).dt.normalize()
    df = df.merge(w[["date", "wind_da_earliest_mw", "wind_fc_available_at_utc", "cutoff_utc"]], on="date", how="left")
    df["is_feature_complete_x"] = df[["neso_daily_cost_gbp", "cost_lag14_gbp", "cost_lag14_7d_mean_gbp", "wind_da_earliest_mw"]].notna().all(axis=1)
    df["cutoff_rule"] = CUTOFF_RULE
    return df


def main() -> None:
    f1 = pd.read_parquet(PROC / "neso_daily_features.parquet")
    df = build(f1, pd.read_parquet(EXT / "elexon_fuel_and_wind.parquet"))
    df.to_parquet(OUT, index=False)
    c = df.loc[df["is_feature_complete_x"]]
    meta = {"rows": len(df), "complete_rows": int(len(c)), "complete_start": str(c["date"].min().date()),
            "complete_end": str(c["date"].max().date()), "f1_complete_rows": int(f1["is_feature_complete"].sum()),
            "cutoff_rule": CUTOFF_RULE, "optional_columns": OPTIONAL, "source": "src/213"}
    OUT.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
