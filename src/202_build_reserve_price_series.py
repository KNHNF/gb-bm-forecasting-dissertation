"""Build a daily positive reserve price series: STOR day-ahead (2021-04 to 2026-03) + EAC Slow Reserve PSR.

Sources (NESO Open Data Licence):
- https://www.neso.energy/data-portal/short-term-operating-reserve-stor-day-ahead-auction-results
  (resource 844a1a65-..., accepted bids carry `Market Clearing Price` in GBP/MW/h)
- EAC auction results, current resource 596f29ac-... (Slow Reserve PSR/NSR from 2026-03-31 22:00 UTC)
STOR ends on 2026-03-31 and PSR starts on EFA day 2026-04-01, so the combined series switches
source there; `reserve_source` flags the structural break.
As-of rule: neither source carries a publication timestamp, so results for delivery day X are
treated as usable only for targets D >= X+1 (available from the last second of London day X).
Features for D use delivery day D-1 and the trailing 7 delivery days ending D-1.
"""

import hashlib
import io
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
UA = {"User-Agent": "Mozilla/5.0 (gb-bm-forecasting research)"}


def http_get(url: str, timeout: int = 180) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_resource(resource_id: str, page_size: int = 32_000) -> pd.DataFrame:
    """Page through one NESO CKAN datastore resource."""
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"resource_id": resource_id, "limit": page_size, "offset": offset})
        batch = json.loads(http_get(f"{API}?{query}"))["result"]["records"]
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


def end_of_london_day_utc(dates) -> pd.Series:
    """Last second of each London calendar date (data dated X usable for targets >= X+1)."""
    values = pd.to_datetime(pd.Series(dates)).dt.normalize()
    return delivery_cutoff_utc(values + pd.Timedelta(days=1)).set_axis(values.index) - pd.Timedelta(seconds=1)


def write_outputs(name: str, features: pd.DataFrame, raw: pd.DataFrame, urls: list[str], rule_note: str, extra: dict | None = None) -> dict:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    out = EXTERNAL / f"{name}.parquet"
    raw_out = EXTERNAL / f"{name}_raw.parquet"
    raw = raw.copy()
    for col in raw.columns[raw.dtypes == object]:
        raw[col] = raw[col].astype("string")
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
        **(extra or {}),
    }
    (EXTERNAL / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def assert_asof(features: pd.DataFrame) -> None:
    """Every used record must be available strictly before the delivery cut-off."""
    used = features.dropna(subset=["source_available_at_utc"])
    if not (used["source_available_at_utc"] < used["cutoff_utc"]).all():
        bad = int((used["source_available_at_utc"] >= used["cutoff_utc"]).sum())
        raise ValueError(f"{bad} feature rows use data available at or after the cut-off")
    if "cutoff_rule" not in features or not (features["cutoff_rule"] == CUTOFF_RULE).all():
        raise ValueError("cutoff_rule label missing")


def latest_admissible(rows: pd.DataFrame, targets, key: str, cols: list[str]) -> pd.DataFrame:
    """For each target date pick the row with the largest `key` whose available_from_utc < cutoff."""
    targets = pd.DatetimeIndex(pd.to_datetime(pd.Series(targets)).dt.normalize().unique()).sort_values()
    cutoffs = delivery_cutoff_utc(targets)
    rows = rows.sort_values([key, "available_from_utc"]).reset_index(drop=True)
    out = []
    for target, cutoff in zip(targets, cutoffs):
        ok = rows.loc[rows["available_from_utc"] < cutoff]
        if ok.empty:
            continue
        best = ok.iloc[-1]
        rec = {"delivery_date": target, "cutoff_utc": cutoff, "source_key": best[key],
               "source_available_at_utc": best["available_from_utc"]}
        rec.update({c: best[c] for c in cols})
        out.append(rec)
    frame = pd.DataFrame(out)
    frame["cutoff_rule"] = CUTOFF_RULE
    return frame

NAME = "reserve_price_stor_eac_sr"
STOR_RESOURCE = "844a1a65-0a3c-4704-b327-d1685d0c397b"
EAC_RESOURCE = "596f29ac-0387-4ba4-a6d3-95c243140707"


def stor_daily(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.loc[raw["Status"].astype(str).str.lower() == "accepted"].copy()
    frame["date"] = pd.to_datetime(frame["Service Delivery From"]).dt.normalize()
    frame["price"] = pd.to_numeric(frame["Market Clearing Price"], errors="coerce")
    frame["mw"] = pd.to_numeric(frame["Contracted MW"], errors="coerce").fillna(0.0)
    frame["pw"] = frame["price"] * frame["mw"]
    daily = frame.groupby("date").agg(pw=("pw", "sum"), mw=("mw", "sum"), price_max=("price", "max"))
    return pd.DataFrame({"reserve_price_gbp_mw_h": daily["pw"] / daily["mw"].where(daily["mw"] > 0),
                         "reserve_price_max": daily["price_max"], "reserve_volume_mw": daily["mw"],
                         "reserve_source": "STOR_DA"})


def eac_sr_daily(raw: pd.DataFrame, product: str = "PSR") -> pd.DataFrame:
    frame = raw.loc[(raw["serviceType"] == "Slow Reserve") & (raw["auctionProduct"] == product)].copy()
    frame = frame.drop_duplicates(["auctionProduct", "deliveryStart", "deliveryEnd"])
    start = pd.to_datetime(frame["deliveryStart"], utc=True)
    frame["date"] = (start.dt.tz_convert(LONDON) + pd.Timedelta(hours=1)).dt.tz_localize(None).dt.normalize()  # EFA day
    frame["price"] = pd.to_numeric(frame["clearingPrice"], errors="coerce")
    frame["mw"] = pd.to_numeric(frame["clearedVolume"], errors="coerce").fillna(0.0)
    frame["pw"] = frame["price"] * frame["mw"]
    daily = frame.groupby("date").agg(pw=("pw", "sum"), mw=("mw", "sum"), price_max=("price", "max"))
    return pd.DataFrame({"reserve_price_gbp_mw_h": daily["pw"] / daily["mw"].where(daily["mw"] > 0),
                         "reserve_price_max": daily["price_max"], "reserve_volume_mw": daily["mw"],
                         "reserve_source": f"EAC_{product}"})


def combine(stor: pd.DataFrame, eac: pd.DataFrame) -> pd.DataFrame:
    eac = eac.loc[~eac.index.isin(stor.index)] if len(stor) else eac  # no overlap expected; STOR kept if any
    daily = pd.concat([stor, eac]).sort_index()
    daily.index.name = "date"
    return daily


def asof_features(daily: pd.DataFrame) -> pd.DataFrame:
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()))
    feats = pd.DataFrame(index=full.index)
    feats["d1_reserve_price_gbp_mw_h"] = full["reserve_price_gbp_mw_h"]
    feats["d1_reserve_price_max"] = full["reserve_price_max"]
    feats["d1_reserve_volume_mw"] = full["reserve_volume_mw"]
    feats["d1_reserve_source"] = full["reserve_source"]
    feats["reserve_price_7d_mean"] = full["reserve_price_gbp_mw_h"].rolling(7, min_periods=4).mean()
    feats["source_date"] = full.index
    feats["delivery_date"] = full.index + pd.Timedelta(days=1)
    feats["source_available_at_utc"] = end_of_london_day_utc(feats["source_date"]).set_axis(feats.index)
    feats["cutoff_utc"] = delivery_cutoff_utc(feats["delivery_date"]).set_axis(feats.index)
    feats.loc[full["reserve_price_gbp_mw_h"].isna(), "source_available_at_utc"] = pd.NaT
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats.reset_index(drop=True)


def main() -> None:
    stor_raw = fetch_resource(STOR_RESOURCE)
    eac_raw = fetch_resource(EAC_RESOURCE)
    daily = combine(stor_daily(stor_raw), eac_sr_daily(eac_raw))
    features = asof_features(daily)
    assert_asof(features)
    raw = pd.concat([stor_raw.assign(source_table="STOR_DA"),
                     eac_raw.loc[eac_raw["serviceType"] == "Slow Reserve"].assign(source_table="EAC_SR")], ignore_index=True)
    switch = str(daily.loc[daily["reserve_source"] != "STOR_DA"].index.min().date()) if (daily["reserve_source"] != "STOR_DA").any() else None
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={STOR_RESOURCE}", f"{API}?resource_id={EAC_RESOURCE}"],
                         "Delivery day X usable for targets D >= X+1 (no publish timestamp); MW-weighted clearing price",
                         {"stor_last_day": str(daily.loc[daily["reserve_source"] == "STOR_DA"].index.max().date()), "eac_first_day": switch})
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
