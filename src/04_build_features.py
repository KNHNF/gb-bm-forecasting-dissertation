"""
Merge all raw datasets and engineer features.

Inputs (from data/raw/):
  system_prices/  -- DISEBSP: NIV, SBP, SSP, volumes, approx_cost_gbp
  demand_outturn/ -- FUELINST: demand_mw per SP
  generation_mix/ -- Carbon Intensity API: wind%, solar%, gas%, nuclear%

NOT merged into the headline table (by design):
  demand_forecast/ (NDF day-ahead demand) -- a real historical archive exists
                    now (data/processed/ndf_day_ahead_demand.csv, 75,742 rows,
                    2022-01-02 to 2026-04-30, built from ndf_publish_chunks via
                    scripts/build_ndf_day_ahead_feature.ps1, exact
                    publishTime_used, valid h=48 timing per
                    docs/70_data_acquisition_register.md). Merged only into the
                    sensitivity file below, not into features.parquet (models
                    05-08 already trained without it). Lagged actual demand
                    (demand_mw) from demand_outturn/ stays the headline
                    substitute until a rerun is authorised.
  generation_availability/ -- merged only into the sensitivity file below, not
                    into headline features.parquet (models 05-08 already trained
                    without it). Pre-2021-04 dates stay NULL; never fill with 0.

Outputs:
  data/processed/features.parquet                    headline feature table (41 cols)
  data/processed/features_sensitivity_avail.parquet   +20 availability cols
  data/processed/features_sensitivity_ndf_demand.parquet  +1 ndf_demand_mw col
  data/processed/features_sensitivity_thermal_constraint.parquet  +2 lag1d/lag7d cols

Feature engineering steps:
  1. Merge on (settlementDate, settlementPeriod)
  2. Drop rows with missing target (approx_cost_gbp)
  3. Filter demand outliers (< 10,000 MW = data artefact)
  4. Filter solar > 50% (data artefact)
  5. Compute wind_mw = (wind_pct / 100) * demand_mw
  6. Add calendar features: hour, day_of_week, month, is_weekend
  7. Add lagged features: NIV, SBP, SSP, cost -- lags 1, 2, 48 SPs
  8. Add 24h rolling mean of NIV and cost
  9. Drop rows with NaN from lagging (first 48 SPs per year)
  10. Save to parquet

Target variable: approx_cost_gbp (GBP per settlement period)
"""

import sys

import pandas as pd
import numpy as np
from pathlib import Path

# ---- PATHS --------------------------------------------------------

ROOT = Path(__file__).parent.parent
RAW  = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# ---- LOAD RAW DATA ------------------------------------------------

def load_system_prices() -> pd.DataFrame:
    f = list((RAW / "system_prices").glob("*.csv"))[0]
    df = pd.read_csv(f)
    keep = ["settlementDate", "settlementPeriod",
            "systemBuyPrice", "systemSellPrice",
            "netImbalanceVolume",
            "totalAcceptedOfferVolume", "totalAcceptedBidVolume",
            "approx_cost_gbp"]
    return df[keep].copy()


def load_demand() -> pd.DataFrame:
    f = list((RAW / "demand_outturn").glob("*.csv"))[0]
    df = pd.read_csv(f)
    return df[["settlementDate", "settlementPeriod", "demand_mw"]].copy()


def load_generation_mix() -> pd.DataFrame:
    f = list((RAW / "generation_mix").glob("*.csv"))[0]
    df = pd.read_csv(f)
    return df[["settlementDate", "settlementPeriod",
               "wind_pct", "solar_pct", "gas_pct",
               "nuclear_pct", "imports_pct"]].copy()


# ---- MERGE --------------------------------------------------------

def merge(sp: pd.DataFrame, demand: pd.DataFrame, mix: pd.DataFrame) -> pd.DataFrame:
    # left join on system prices (that's the target -- must keep all its rows)
    df = sp.merge(demand, on=["settlementDate", "settlementPeriod"], how="left")
    df = df.merge(mix,   on=["settlementDate", "settlementPeriod"], how="left")
    return df


def merge_availability(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join day-ahead FOU2T14D availability (daily, ex-ante).

    Archive starts 2021-04-03; pre-2021 rows keep NULL availability columns.
    publishTime_used is audit metadata only, not a model feature.
    """
    av_path = RAW / "generation_availability" / "fou2t14d_day_ahead_wide.parquet"
    if not av_path.exists():
        print(f"  availability: {av_path.name} missing, skipping sensitivity merge")
        return df.copy()

    av = pd.read_parquet(av_path)
    av["settlementDate"] = pd.to_datetime(av["settlementDate"])
    feat_cols = ["settlementDate"] + [
        c for c in av.columns if c.startswith("avail_")
    ]
    out = df.merge(av[feat_cols], on="settlementDate", how="left")
    matched_days = out.loc[out["avail_sum"].notna(), "settlementDate"].nunique()
    print(f"  availability: {len(av):,} daily rows joined; "
          f"{matched_days:,} calendar days with non-null avail in feature table")
    return out


def merge_ndf_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join NDF day-ahead demand forecast (genuinely ex-ante, per-SP).

    Archive covers 2022-01-02 to 2026-04-30; outside that range or where a
    date was excluded from the audit, ndf_demand_mw stays NULL, never filled.
    publishTime_used / target_local_midnight_utc are audit metadata only, not
    model features.
    """
    ndf_path = PROC / "ndf_day_ahead_demand.csv"
    if not ndf_path.exists():
        print(f"  ndf_demand: {ndf_path.name} missing, skipping sensitivity merge")
        return df.copy()

    ndf = pd.read_csv(ndf_path)
    ndf["settlementDate"] = pd.to_datetime(ndf["settlementDate"])
    ndf = ndf[["settlementDate", "settlementPeriod", "ndf_demand_mw"]]

    dup = ndf.duplicated(subset=["settlementDate", "settlementPeriod"]).sum()
    if dup:
        raise ValueError(f"ndf_day_ahead_demand.csv has {dup} duplicate (date, SP) keys")

    out = df.merge(ndf, on=["settlementDate", "settlementPeriod"], how="left")
    matched = out["ndf_demand_mw"].notna().sum()
    print(f"  ndf_demand: {len(ndf):,} SP rows joined; "
          f"{matched:,}/{len(out):,} feature-table SP rows matched "
          f"({100 * matched / len(out):.1f}%)")
    return out


def merge_thermal_constraint(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join LAGGED thermal constraint cost (never same-day).

    NESO's Constraint Breakdown Costs and Volume dataset reports what was
    actually incurred on a date, an outcome, not a forecast: no
    publication-time field exists, and a "cost" is inherently ex-post.
    Same-day values are therefore never merged here. Only lag1d (yesterday,
    known before today's forecast day begins) and lag7d (same weekday last
    week, matches the existing per-SP lag336/7-day pattern) are admissible
    for h=48 and are the only columns this function adds.
    """
    src_path = ROOT / "data" / "raw" / "constraint_breakdown" / "constraint_breakdown_2017-2027.csv"
    if not src_path.exists():
        print(f"  thermal_constraint: {src_path.name} missing, skipping sensitivity merge")
        return df.copy()

    tc = pd.read_csv(src_path)
    tc = tc[["Date", "Thermal constraints cost"]].rename(
        columns={"Date": "settlementDate", "Thermal constraints cost": "thermal_constraint_cost"})
    # Date format is inconsistent across fiscal-year resources (some
    # "YYYY-MM-DD", some "YYYY-MM-DDTHH:MM:SS"), format='mixed' handles both.
    tc["settlementDate"] = pd.to_datetime(tc["settlementDate"], format="mixed")
    tc = tc.sort_values("settlementDate").drop_duplicates(subset=["settlementDate"])

    lag1 = tc.copy()
    lag1["settlementDate"] = lag1["settlementDate"] + pd.Timedelta(days=1)
    lag1 = lag1.rename(columns={"thermal_constraint_cost": "thermal_constraint_cost_lag1d"})

    lag7 = tc.copy()
    lag7["settlementDate"] = lag7["settlementDate"] + pd.Timedelta(days=7)
    lag7 = lag7.rename(columns={"thermal_constraint_cost": "thermal_constraint_cost_lag7d"})

    out = df.merge(lag1, on="settlementDate", how="left")
    out = out.merge(lag7, on="settlementDate", how="left")
    matched = out["thermal_constraint_cost_lag1d"].notna().sum()
    print(f"  thermal_constraint: {len(tc):,} daily rows joined (lag1d/lag7d only, "
          f"same-day never merged, inadmissible by construction); "
          f"{matched:,}/{len(out):,} feature-table SP rows matched "
          f"({100 * matched / len(out):.1f}%)")
    return out


# ---- CLEAN --------------------------------------------------------

def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)

    # drop rows with no target
    df = df.dropna(subset=["approx_cost_gbp"])

    # filter date range
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    df = df[df["settlementDate"] >= "2019-01-01"]

    # demand outliers (telemetry spikes or zero readings)
    df = df[df["demand_mw"].notna() & (df["demand_mw"] >= 10_000)]

    # solar data corruption
    df = df[df["solar_pct"].isna() | (df["solar_pct"] <= 50)]

    print(f"Rows after cleaning: {len(df)} (dropped {n0 - len(df)})")
    return df


# ---- FEATURE ENGINEERING ------------------------------------------

def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"]         = ((df["settlementPeriod"] - 1) / 2).astype(int)
    df["half_hour"]    = (df["settlementPeriod"] % 2 == 0).astype(int)
    df["day_of_week"]  = df["settlementDate"].dt.dayofweek   # 0=Mon
    df["month"]        = df["settlementDate"].dt.month
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["season"]       = df["month"].map(
        {12:0, 1:0, 2:0,   # winter
          3:1, 4:1, 5:1,   # spring
          6:2, 7:2, 8:2,   # summer
          9:3,10:3,11:3}   # autumn
    )
    return df


def add_wind_mw(df: pd.DataFrame) -> pd.DataFrame:
    df["wind_mw"] = (df["wind_pct"] / 100.0) * df["demand_mw"]
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged features. Sort by time first; lag by SP count."""
    df = df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)

    lag_cols = ["netImbalanceVolume", "systemBuyPrice", "systemSellPrice",
                "approx_cost_gbp", "demand_mw", "wind_mw"]

    for col in lag_cols:
        if col not in df.columns:
            continue
        for lag in [1, 2, 48]:          # 30 min, 1 hour, 24 hours
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # 24h rolling mean (48 SPs) of key signals
    for col in ["netImbalanceVolume", "approx_cost_gbp"]:
        if col in df.columns:
            df[f"{col}_roll48"] = df[col].shift(1).rolling(48).mean()

    return df


# Default behaviour is unchanged: demand and generation mix are numbered from 00:00 UTC.
# With --settlement-aligned they are re-keyed to official settlement date and period
# (period 1 starts at local midnight; 46 and 50 period days on clock changes) and the
# outputs get an _aligned suffix so the original parquet files are never overwritten.
ALIGNED = "--settlement-aligned" in sys.argv
SUFFIX = "_aligned" if ALIGNED else ""


def rekey_to_settlement(df: pd.DataFrame) -> pd.DataFrame:
    """Turn (UTC date, UTC half-hour index) into (official settlement date, period)."""
    utc = pd.to_datetime(df["settlementDate"], utc=True) + pd.to_timedelta(
        (df["settlementPeriod"] - 1) * 30, unit="m")
    local = utc.dt.tz_convert("Europe/London")
    elapsed = (utc - local.dt.normalize()).dt.total_seconds()
    out = df.copy()
    out["settlementDate"] = local.dt.strftime("%Y-%m-%d")
    out["settlementPeriod"] = (elapsed // 1800).astype(int) + 1
    return out.drop_duplicates(subset=["settlementDate", "settlementPeriod"])


# ---- MAIN ---------------------------------------------------------

def run():
    print("Loading raw datasets...")
    sp     = load_system_prices()
    demand = load_demand()
    mix    = load_generation_mix()
    if ALIGNED:
        demand = rekey_to_settlement(demand)
        mix    = rekey_to_settlement(mix)

    print(f"  system_prices:   {len(sp)} rows")
    print(f"  demand_outturn:  {len(demand)} rows")
    print(f"  generation_mix:  {len(mix)} rows")

    print("\nMerging...")
    df = merge(sp, demand, mix)
    print(f"  merged:          {len(df)} rows")

    print("\nCleaning...")
    df = clean(df)

    print("\nEngineering features...")
    df = add_calendar(df)
    df = add_wind_mw(df)
    df = add_lags(df)

    # drop rows with NaN from lagging
    n_before = len(df)
    df = df.dropna(subset=[c for c in df.columns if "_lag" in c or "_roll" in c])
    print(f"  dropped {n_before - len(df)} rows with NaN from lagging")

    # save headline table (unchanged schema for models 05-08)
    out = PROC / f"features{SUFFIX}.parquet"
    df.to_parquet(out, index=False)
    print(f"\nSaved {len(df)} rows to {out}")

    # sensitivity: availability from 2021-04 (requires model rerun to use)
    sens = merge_availability(df)
    sens_out = PROC / f"features_sensitivity_avail{SUFFIX}.parquet"
    sens.to_parquet(sens_out, index=False)
    avail_cols = [c for c in sens.columns if c.startswith("avail_")]
    nn = sens["avail_sum"].notna().sum() if "avail_sum" in sens.columns else 0
    print(f"Saved {len(sens)} rows x {len(sens.columns)} cols to {sens_out}")
    print(f"  availability cols ({len(avail_cols)}): non-null avail_sum on "
          f"{nn:,}/{len(sens):,} SP rows ({100*nn/len(sens):.1f}%)")

    # sensitivity: NDF day-ahead demand forecast (requires model rerun to use)
    ndf_sens = merge_ndf_demand(df)
    ndf_sens_out = PROC / f"features_sensitivity_ndf_demand{SUFFIX}.parquet"
    ndf_sens.to_parquet(ndf_sens_out, index=False)
    nn_ndf = ndf_sens["ndf_demand_mw"].notna().sum() if "ndf_demand_mw" in ndf_sens.columns else 0
    print(f"Saved {len(ndf_sens)} rows x {len(ndf_sens.columns)} cols to {ndf_sens_out}")
    print(f"  ndf_demand_mw: non-null on {nn_ndf:,}/{len(ndf_sens):,} SP rows "
          f"({100*nn_ndf/len(ndf_sens):.1f}%)")

    # sensitivity: lagged thermal constraint cost (requires model rerun to use)
    tc_sens = merge_thermal_constraint(df)
    tc_sens_out = PROC / f"features_sensitivity_thermal_constraint{SUFFIX}.parquet"
    tc_sens.to_parquet(tc_sens_out, index=False)
    nn_tc = tc_sens["thermal_constraint_cost_lag1d"].notna().sum() if "thermal_constraint_cost_lag1d" in tc_sens.columns else 0
    print(f"Saved {len(tc_sens)} rows x {len(tc_sens.columns)} cols to {tc_sens_out}")
    print(f"  thermal_constraint_cost_lag1d: non-null on {nn_tc:,}/{len(tc_sens):,} SP rows "
          f"({100*nn_tc/len(tc_sens):.1f}%)")

    print("\n--- Sanity check ---")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"\nDate range: {df['settlementDate'].min().date()} to {df['settlementDate'].max().date()}")
    print(f"\nTarget (approx_cost_gbp):")
    print(f"  mean:   £{df['approx_cost_gbp'].mean():,.0f} / SP")
    print(f"  median: £{df['approx_cost_gbp'].median():,.0f} / SP")
    print(f"  max:    £{df['approx_cost_gbp'].max():,.0f} / SP")
    print(f"  min:    £{df['approx_cost_gbp'].min():,.0f} / SP")
    print(f"\nNIV range: {df['netImbalanceVolume'].min():.0f} to {df['netImbalanceVolume'].max():.0f} MWh")
    print(f"Wind range: {df['wind_mw'].min():.0f} to {df['wind_mw'].max():.0f} MW")
    print(f"\nMissing values per column:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.any() else "  none")


if __name__ == "__main__":
    run()
