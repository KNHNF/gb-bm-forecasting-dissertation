"""Fetch NESO interconnector trade (requirement and auction summary) data, lagged features.

Source: https://www.neso.energy/data-portal/interconnector-requirement-and-auction-summary-data
(NESO Open Data Licence). Trades are intraday, so only lags are admissible.
As-of rule: a trade is usable for target D only if its delivery day is <= D-1 AND its
'Published DateTime' is before the cut-off. The timestamp zone is undocumented; it is
parsed as UTC, which is the later (conservative) instant whenever UK time is BST.
Features: count and volumes of trades delivered on D-1, and a 7-day sum ending D-1.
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

NAME = "ic_trades"
RESOURCE = "6a928369-bed3-445f-af8a-69cdb2cc5089"


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["published_utc"] = pd.to_datetime(frame["Published DateTime"], utc=True)
    start = pd.to_datetime(frame["Start Time"], utc=True)
    frame["trade_delivery_date"] = start.dt.tz_convert(LONDON).dt.tz_localize(None).dt.normalize()
    frame["volume"] = pd.to_numeric(frame["Volume Required"], errors="coerce")
    frame["is_buy"] = frame["Buy Sell"].str.lower().eq("buy")
    return frame


def asof_features(frame: pd.DataFrame, target_dates) -> pd.DataFrame:
    targets = pd.to_datetime(pd.Series(target_dates)).dt.normalize()
    cutoffs = delivery_cutoff_utc(targets)
    rows = []
    by_day = {d: g for d, g in frame.groupby("trade_delivery_date")}
    for target, cutoff in zip(targets, cutoffs):
        def admissible(day):
            g = by_day.get(day)
            return g.loc[g["published_utc"] < cutoff] if g is not None else frame.iloc[0:0]
        d1 = admissible(target - pd.Timedelta(days=1))
        week = pd.concat([admissible(target - pd.Timedelta(days=k)) for k in range(1, 8)])
        used = pd.concat([d1, week])
        rows.append({
            "delivery_date": target, "cutoff_utc": cutoff,
            "ic_trades_dm1_count": len(d1), "ic_trades_dm1_buy_mw": d1.loc[d1["is_buy"], "volume"].sum(),
            "ic_trades_dm1_sell_mw": d1.loc[~d1["is_buy"], "volume"].sum(),
            "ic_trades_7d_count": len(week), "ic_trades_7d_volume_mw": week["volume"].sum(),
            "source_available_at_utc": used["published_utc"].max() if len(used) else pd.NaT,
        })
    out = pd.DataFrame(rows)
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    return out


def main() -> None:
    raw = fetch_resource(RESOURCE)
    frame = clean(raw)
    targets = pd.date_range(frame["trade_delivery_date"].min() + pd.Timedelta(days=1), frame["trade_delivery_date"].max() + pd.Timedelta(days=1))
    features = asof_features(frame, targets)
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={RESOURCE}"],
                         "trades delivered <= D-1 and published before cut-off (Published DateTime parsed as UTC)")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
