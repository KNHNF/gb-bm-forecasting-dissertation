"""Stream-audit NESO embedded forecast archives for ex-ante daily features."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "embedded_wind_solar"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CHUNK_ROWS = 250_000
YEARS = range(2019, 2027)


def yearly_output(year: int) -> Path:
    return PROC / f"neso_embedded_ex_ante_{year}.parquet"


def audit_year(year: int) -> dict:
    source = RAW / ("embedded_archive_2026_h1.csv" if year == 2026 else f"embedded_archive_{year}.csv")
    if not source.exists():
        raise FileNotFoundError(source)
    best = pd.DataFrame()
    raw_rows = eligible_rows = 0
    for chunk in pd.read_csv(source, chunksize=CHUNK_ROWS):
        required = {"SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "Forecast_Datetime"}
        if missing := required.difference(chunk.columns):
            raise ValueError(f"{source.name} missing {sorted(missing)}")
        raw_rows += len(chunk)
        chunk["date"] = pd.to_datetime(chunk["SETTLEMENT_DATE"], utc=True).dt.normalize()
        chunk["forecast_timestamp_utc"] = pd.to_datetime(chunk["Forecast_Datetime"], format="mixed", errors="coerce", utc=True)
        eligible = chunk.loc[chunk["forecast_timestamp_utc"] < chunk["date"]].copy()
        eligible_rows += len(eligible)
        keep = ["date", "SETTLEMENT_PERIOD", "forecast_timestamp_utc", "EMBEDDED_WIND_FORECAST", "EMBEDDED_SOLAR_FORECAST"]
        best = pd.concat([best, eligible[keep]], ignore_index=True).sort_values("forecast_timestamp_utc").drop_duplicates(["date", "SETTLEMENT_PERIOD"], keep="last")
    best.to_parquet(yearly_output(year), index=False)
    return {"year": year, "raw_rows": raw_rows, "eligible_rows": eligible_rows, "selected_rows": len(best), "date_min": best["date"].min(), "date_max": best["date"].max()}


def finalise() -> pd.DataFrame:
    frames = [pd.read_parquet(yearly_output(year)) for year in YEARS if yearly_output(year).exists()]
    if len(frames) != len(YEARS):
        raise ValueError("all yearly audits must complete before finalise")
    sp = pd.concat(frames, ignore_index=True).sort_values("forecast_timestamp_utc").drop_duplicates(["date", "SETTLEMENT_PERIOD"], keep="last")
    sp["date"] = pd.to_datetime(sp["date"], utc=True).dt.tz_localize(None)
    if sp.duplicated(["date", "SETTLEMENT_PERIOD"]).any():
        raise ValueError("duplicate selected settlement periods")
    daily = sp.groupby("date", as_index=False).agg(embedded_wind_forecast_mean_mw=("EMBEDDED_WIND_FORECAST", "mean"), embedded_solar_forecast_mean_mw=("EMBEDDED_SOLAR_FORECAST", "mean"), settlement_periods=("SETTLEMENT_PERIOD", "count"), forecast_timestamp_used=("forecast_timestamp_utc", "max"))
    daily["is_complete_settlement_day"] = daily["settlement_periods"].isin([46, 48, 50])
    daily.to_parquet(PROC / "neso_embedded_wind_solar_ex_ante.parquet", index=False)
    return daily


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int)
    parser.add_argument("--finalise", action="store_true")
    args = parser.parse_args()
    if (args.year is None) == (not args.finalise):
        raise ValueError("choose --year or --finalise")
    if args.year is not None:
        audit = pd.DataFrame([audit_year(args.year)])
        audit.to_csv(RESULTS / f"23_neso_embedded_audit_{args.year}.csv", index=False)
        print(audit.to_string(index=False))
    else:
        daily = finalise()
        pd.DataFrame([{ "daily_rows": len(daily), "complete_days": int(daily.is_complete_settlement_day.sum()), "date_min": daily.date.min(), "date_max": daily.date.max() }]).to_csv(RESULTS / "23_neso_embedded_audit.csv", index=False)
        print(f"saved {len(daily)} daily rows")

if __name__ == "__main__":
    main()