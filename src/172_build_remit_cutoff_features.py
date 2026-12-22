"""Fetch immutable REMIT publication days and build a past-only overlap feature."""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "remit_publications"
RESULTS = ROOT / "results"
URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT"
REQUIRED_COLUMNS = ["mrid", "revisionNumber", "publishTime", "eventStartTime", "eventEndTime", "eventStatus", "unavailableCapacity", "fuelType"]


def fetch_publication_day(day: pd.Timestamp) -> list[dict]:
    start = day.normalize().tz_localize("UTC")
    end = start + pd.Timedelta(days=1)
    response = requests.get(URL, params={
        "publishDateTimeFrom": start.isoformat().replace("+00:00", "Z"),
        "publishDateTimeTo": end.isoformat().replace("+00:00", "Z"),
        "format": "json",
    }, timeout=120)
    response.raise_for_status()
    return response.json()["data"]


def cache_publication_days(start: str, end: str, sleep_seconds: float = 0.15) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    daily_audit = []
    for day in pd.date_range(start, end, freq="D"):
        path = RAW / f"remit_published_{day.date().isoformat()}.json"
        if path.exists():
            records = json.loads(path.read_text(encoding="utf-8"))
            source = "cache"
        else:
            records = fetch_publication_day(day)
            path.write_text(json.dumps(records), encoding="utf-8")
            source = "api"
            time.sleep(sleep_seconds)
        daily_audit.append({"publication_date": day.date().isoformat(), "records": len(records), "source": source, "file": path.name})
        print(f"{day.date().isoformat()}: {len(records)} records ({source})")
    return pd.DataFrame(daily_audit)


def active_overlap(messages: pd.DataFrame, cutoff: pd.Timestamp, period_start: pd.Timestamp) -> pd.DataFrame:
    if messages.empty:
        return messages.copy()
    frame = messages.copy()
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"REMIT messages missing required fields: {sorted(missing)}")
    for column in ["publishTime", "eventStartTime", "eventEndTime"]:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
    period_end = period_start + pd.Timedelta(minutes=30)
    eligible = frame.loc[
        (frame["publishTime"] <= cutoff)
        & (frame["eventStartTime"] < period_end)
        & (frame["eventEndTime"] > period_start)
    ].copy()
    eligible["revisionNumber"] = pd.to_numeric(eligible["revisionNumber"], errors="raise")
    latest = eligible.sort_values(["mrid", "revisionNumber", "publishTime"]).drop_duplicates("mrid", keep="last")
    return latest.loc[latest["eventStatus"].eq("Active")].copy()


def aggregate_unavailability(notices: pd.DataFrame) -> dict:
    if notices.empty:
        return {"active_notice_count": 0, "active_asset_count": 0, "same_asset_extra_notices": 0, "unavailable_mw_capped": 0.0}
    work = notices.copy()
    work["unavailableCapacity"] = pd.to_numeric(work["unavailableCapacity"], errors="coerce").fillna(0.0)
    if "assetId" not in work:
        return {"active_notice_count": len(work), "active_asset_count": 0, "same_asset_extra_notices": 0, "unavailable_mw_capped": float(work["unavailableCapacity"].sum())}
    fallback_asset = work["mrid"] if "mrid" in work else pd.Series(work.index.astype(str), index=work.index)
    work["assetId"] = work["assetId"].fillna(fallback_asset)
    if "normalCapacity" in work:
        work["normalCapacity"] = pd.to_numeric(work["normalCapacity"], errors="coerce")
    else:
        work["normalCapacity"] = float("nan")
    grouped = work.groupby("assetId", dropna=False).agg(
        unavailable_mw=("unavailableCapacity", "sum"), normal_capacity_mw=("normalCapacity", "max"), notices=("unavailableCapacity", "count")
    )
    capped = grouped["unavailable_mw"].where(grouped["normal_capacity_mw"].isna(), grouped[["unavailable_mw", "normal_capacity_mw"]].min(axis=1))
    return {
        "active_notice_count": int(len(work)),
        "active_asset_count": int(len(grouped)),
        "same_asset_extra_notices": int((grouped["notices"] - 1).clip(lower=0).sum()),
        "unavailable_mw_capped": float(capped.sum()),
    }


def load_cached_messages() -> pd.DataFrame:
    paths = sorted(RAW.glob("remit_published_*.json"))
    records = []
    for path in paths:
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    return pd.DataFrame(records)


def period_audit(messages: pd.DataFrame, period_start: pd.Timestamp) -> dict:
    if period_start.tzinfo is None:
        period_start = period_start.tz_localize("UTC")
    cutoff = period_start - pd.Timedelta(hours=2)
    selected = active_overlap(messages, cutoff, period_start)
    aggregate = aggregate_unavailability(selected)
    return {
        "period_start_utc": period_start.isoformat(),
        "cutoff_utc": cutoff.isoformat(),
        "cached_messages": len(messages),
        **aggregate,
        "cache_limit": "Messages published before the cached start date are not represented.",
    }


def main(start: str, end: str, audit_period: str | None) -> None:
    audit = cache_publication_days(start, end)
    audit.to_csv(RESULTS / "172_remit_publication_cache_audit.csv", index=False)
    print(f"Saved {len(audit)} publication-day records to {RESULTS / '172_remit_publication_cache_audit.csv'}")
    if audit_period:
        report = pd.DataFrame([period_audit(load_cached_messages(), pd.Timestamp(audit_period))])
        report.to_csv(RESULTS / "172_remit_cutoff_period_audit.csv", index=False)
        print(report.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="Publication-date start, inclusive.")
    parser.add_argument("--end", required=True, help="Publication-date end, inclusive.")
    parser.add_argument("--audit-period", help="UTC settlement-period start to inspect after caching.")
    args = parser.parse_args()
    main(args.start, args.end, args.audit_period)
