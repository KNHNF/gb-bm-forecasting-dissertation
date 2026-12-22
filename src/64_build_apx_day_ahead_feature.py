"""Build a local-time APX day-ahead price candidate from immutable MID chunks."""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "market_index" / "apx_day_ahead_chunks"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
LONDON = ZoneInfo("Europe/London")


def main() -> None:
    records = []
    for path in sorted(RAW.glob("delivery_*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row.get("dataProvider") != "APXMIDP":
                continue
            timestamp = pd.Timestamp(row["startTime"], tz="UTC")
            records.append({
                "start_time_utc": timestamp,
                "settlementDate": timestamp.tz_convert(LONDON).date().isoformat(),
                "source_settlement_date": row["settlementDate"],
                "source_settlement_period": row["settlementPeriod"],
                "apx_day_ahead_price": row["price"],
                "apx_day_ahead_volume": row["volume"],
            })
    frame = pd.DataFrame(records).sort_values("start_time_utc")
    duplicated = frame.duplicated("start_time_utc", keep=False)
    duplicate_conflicts = (
        frame.loc[duplicated]
        .groupby("start_time_utc")[["source_settlement_date", "source_settlement_period", "apx_day_ahead_price", "apx_day_ahead_volume"]]
        .nunique()
        .max(axis=1)
        .gt(1)
        .sum()
    )
    if duplicate_conflicts:
        raise ValueError(f"Found {duplicate_conflicts} conflicting UTC boundary duplicates.")
    frame = frame.drop_duplicates("start_time_utc", keep="first")
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    frame["settlementPeriod"] = frame.groupby("settlementDate").cumcount() + 1
    counts = frame.groupby("settlementDate")["settlementPeriod"].max().rename("apx_period_count")
    frame = frame.merge(counts, on="settlementDate", how="left")
    if frame["apx_day_ahead_price"].isna().any():
        raise ValueError("APX candidate contains missing prices.")
    PROCESSED.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    output = PROCESSED / "apx_day_ahead_price.parquet"
    frame.to_parquet(output, index=False)
    audit = pd.DataFrame([{
        "raw_apx_rows": len(records),
        "exact_utc_duplicates_removed": int(duplicated.sum() // 2),
        "conflicting_duplicates": int(duplicate_conflicts),
        "derived_rows": len(frame),
        "derived_dates": int(frame["settlementDate"].nunique()),
        "start_date": frame["settlementDate"].min().date().isoformat(),
        "end_date": frame["settlementDate"].max().date().isoformat(),
    }])
    audit.to_csv(RESULTS / "65_apx_day_ahead_feature_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
