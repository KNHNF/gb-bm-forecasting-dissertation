"""Fetch NESO EAC response/reserve auction results summaries (as-of safe daily features).

Source: https://www.neso.energy/data-portal/eac-auction-results (NESO Open Data Licence).
As-of rule (data_acquisition_spec, Additional candidate sources): the dataset has no
publication timestamp, so results for EFA delivery day X are treated as available only
from 00:00 Europe/London at the start of X+1. For target day D this admits delivery
days <= D-1. Revisit once the publication time is documented.
`deliveryStart` is UTC (EFA 1 starts 23:00 UK local on the previous day).
"""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
EXTERNAL = ROOT / "data" / "external"
API = "https://api.neso.energy/api/3/action/datastore_search"
LONDON = "Europe/London"
CUTOFF_RULE = "headline_london_D0"


def fetch_resource(resource_id: str, page_size: int = 32_000) -> pd.DataFrame:
    """Page through one NESO CKAN datastore resource."""
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"resource_id": resource_id, "limit": page_size, "offset": offset})
        with urllib.request.urlopen(f"{API}?{query}", timeout=180) as response:
            batch = json.load(response)["result"]["records"]
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
        time.sleep(0.2)
    frame = pd.DataFrame(rows)
    frame["source_resource_id"] = resource_id
    return frame.drop(columns=["_id"], errors="ignore")


def delivery_cutoff_utc(dates) -> pd.Series:
    """00:00 Europe/London at the start of each delivery date, in UTC (DST-aware)."""
    values = pd.to_datetime(pd.Series(dates), errors="raise")
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert(LONDON).dt.tz_localize(None)
    return values.dt.normalize().dt.tz_localize(LONDON).dt.tz_convert("UTC")


def write_outputs(name: str, features: pd.DataFrame, raw: pd.DataFrame, urls: list[str], rule_note: str) -> dict:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    out = EXTERNAL / f"{name}.parquet"
    raw_out = EXTERNAL / f"{name}_raw.parquet"
    raw.to_parquet(raw_out, index=False)
    features.to_parquet(out, index=False)
    meta = {
        "source_urls": urls,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_rows": int(len(raw)),
        "feature_rows": int(len(features)),
        "delivery_date_min": str(features["delivery_date"].min().date()) if len(features) else None,
        "delivery_date_max": str(features["delivery_date"].max().date()) if len(features) else None,
        "cutoff_rule": CUTOFF_RULE,
        "asof_rule": rule_note,
        "raw_sha256": hashlib.sha256(raw_out.read_bytes()).hexdigest(),
        "features_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "script": Path(__file__).name,
    }
    (EXTERNAL / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def assert_asof(features: pd.DataFrame) -> None:
    """Every used record must be available strictly before the delivery cut-off."""
    used = features.dropna(subset=["source_available_at_utc"])
    if not (used["source_available_at_utc"] < used["cutoff_utc"]).all():
        bad = int((used["source_available_at_utc"] >= used["cutoff_utc"]).sum())
        raise ValueError(f"{bad} feature rows use data available at or after the cut-off")

NAME = "eac_auction_results"
RESOURCES = {
    "FY2023": "be5c6b0d-a335-4859-93f2-389585b4e9a1",
    "FY2024": "ab130833-3ce4-4361-90fb-69fa3cf30f15",
    "FY2025": "be55ee51-b79e-47da-b71e-a0f8865d9d66",
    "current": "596f29ac-0387-4ba4-a6d3-95c243140707",
}
FAMILY = {"Response": "response", "Balancing Reserve": "br", "Quick Reserve": "qr", "Slow Reserve": "sr"}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    start = pd.to_datetime(frame["deliveryStart"], utc=True)
    frame["efa_delivery_date"] = (start.dt.tz_convert(LONDON) + pd.Timedelta(hours=1)).dt.tz_localize(None).dt.normalize()
    frame["available_from_utc"] = delivery_cutoff_utc(frame["efa_delivery_date"] + pd.Timedelta(days=1)).set_axis(frame.index) - pd.Timedelta(seconds=1)  # end of that London day
    frame["family"] = frame["serviceType"].map(FAMILY).fillna("other")
    frame["clearingPrice"] = pd.to_numeric(frame["clearingPrice"], errors="coerce")
    frame["clearedVolume"] = pd.to_numeric(frame["clearedVolume"], errors="coerce")
    return frame.drop_duplicates(["auctionProduct", "deliveryStart", "deliveryEnd", "clearingPrice", "clearedVolume"])


def daily_by_delivery(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["efa_delivery_date", "family"]).agg(
        price_mean=("clearingPrice", "mean"), price_max=("clearingPrice", "max"),
        volume_sum=("clearedVolume", "sum"), available_from_utc=("available_from_utc", "max"),
    ).reset_index()
    wide = grouped.pivot(index="efa_delivery_date", columns="family", values=["price_mean", "price_max", "volume_sum"])
    wide.columns = [f"eac_{fam}_{stat}" for stat, fam in wide.columns]
    wide["available_from_utc"] = grouped.groupby("efa_delivery_date")["available_from_utc"].max()
    return wide.reset_index()


def asof_features(daily: pd.DataFrame, target_dates) -> pd.DataFrame:
    """For each target D, take the latest delivery day whose results are available before the cut-off."""
    targets = pd.DataFrame({"delivery_date": pd.to_datetime(pd.Series(target_dates)).dt.normalize()})
    targets["cutoff_utc"] = delivery_cutoff_utc(targets["delivery_date"]).set_axis(targets.index)
    right = daily.sort_values("available_from_utc").rename(columns={"available_from_utc": "source_available_at_utc"})
    out = pd.merge_asof(
        targets.sort_values("cutoff_utc"), right, left_on="cutoff_utc", right_on="source_available_at_utc",
        direction="backward", allow_exact_matches=False,
    )
    out = out.rename(columns={"efa_delivery_date": "source_delivery_date"})
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    return out.sort_values("delivery_date").reset_index(drop=True)


def main() -> None:
    raw = pd.concat([fetch_resource(rid).assign(vintage_label=label) for label, rid in RESOURCES.items()], ignore_index=True)
    daily = daily_by_delivery(clean(raw))
    targets = pd.date_range(daily["efa_delivery_date"].min() + pd.Timedelta(days=1), daily["efa_delivery_date"].max() + pd.Timedelta(days=1))
    features = asof_features(daily, targets)
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={r}" for r in RESOURCES.values()],
                         "EFA delivery day X usable from 00:00 Europe/London on X+1 (no publish timestamp)")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
