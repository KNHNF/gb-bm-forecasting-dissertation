"""Build a separate FOU2T14D table using a Europe/London day-ahead cutoff."""

from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "generation_availability" / "chunks"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
LONDON = ZoneInfo("Europe/London")


def local_midnight_utc(dates: pd.Series) -> pd.Series:
    local = pd.to_datetime(dates).dt.normalize().dt.tz_localize(
        LONDON, ambiguous="raise", nonexistent="raise"
    )
    return local.dt.tz_convert("UTC")


def process_chunk(path: Path) -> tuple[pd.DataFrame, int, int]:
    part = pd.read_parquet(path)
    if part.empty:
        return pd.DataFrame(), 0, 0
    part = part[["forecastDate", "fuelType", "outputUsable", "publishTime"]].copy()
    part["forecastDate"] = pd.to_datetime(part["forecastDate"]).dt.normalize()
    part["publishTime"] = pd.to_datetime(part["publishTime"], utc=True)
    part["cutoff"] = local_midnight_utc(part["forecastDate"])
    retained = part.loc[part["publishTime"] < part["cutoff"]].drop(columns="cutoff")
    return retained, len(part), len(retained)


def main() -> None:
    paths = sorted(RAW.glob("pub_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No FOU2T14D chunks found under {RAW}")
    batches: list[pd.DataFrame] = []
    raw_rows = retained_rows = 0
    for index, path in enumerate(paths, start=1):
        retained, total, kept = process_chunk(path)
        raw_rows += total
        retained_rows += kept
        if not retained.empty:
            batches.append(retained)
        if len(batches) >= 60:
            batches = [pd.concat(batches, ignore_index=True).sort_values("publishTime").drop_duplicates(
                ["forecastDate", "fuelType"], keep="last"
            )]
        if index % 100 == 0:
            retained_count = sum(len(batch) for batch in batches)
            print(f"  {index}/{len(paths)} chunks, {retained_count:,} retained fuel-date records", flush=True)

    best = pd.concat(batches, ignore_index=True).sort_values("publishTime").drop_duplicates(
        ["forecastDate", "fuelType"], keep="last"
    )
    if best.empty:
        raise ValueError("No records remain before the local delivery-day cutoff.")
    wide = best.pivot_table(index="forecastDate", columns="fuelType", values="outputUsable", aggfunc="last")
    wide = wide.add_prefix("avail_")
    wide["avail_sum"] = wide.sum(axis=1, min_count=1)
    published = best.groupby("forecastDate")["publishTime"].max().rename("publishTime_used")
    wide = wide.join(published).reset_index().rename(columns={"forecastDate": "settlementDate"})
    wide["settlementDate"] = wide["settlementDate"].dt.date.astype(str)
    wide = wide.sort_values("settlementDate").reset_index(drop=True)

    PROC.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = PROC / "fou2t14d_day_ahead_london.parquet"
    wide.to_parquet(output, index=False)
    audit = pd.DataFrame([{
        "raw_chunks": len(paths), "raw_rows": raw_rows, "retained_rows": retained_rows,
        "excluded_at_or_after_local_cutoff": raw_rows - retained_rows,
        "delivery_days": wide["settlementDate"].nunique(),
        "first_delivery_date": wide["settlementDate"].min(),
        "last_delivery_date": wide["settlementDate"].max(),
    }])
    audit.to_csv(RESULTS / "56_fou2t14d_london_cutoff_audit.csv", index=False)
    print(audit.to_string(index=False))
    print(f"Wrote {len(wide):,} delivery-day rows to {output}")


if __name__ == "__main__":
    main()
