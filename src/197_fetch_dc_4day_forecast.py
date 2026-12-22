"""Fetch NESO Dynamic Containment 4-day forecast history (as-of safe daily features).

Source: https://www.neso.energy/data-portal/dynamic-containment-4-day-forecast (NESO Open Data Licence).
As-of rule (docs/155 date-level rule): a forecast created on date C is usable from
00:00 Europe/London on C+1, so target D may use forecasts with Forecast_Created <= D-1.
The latest admissible forecast for D is kept.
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

NAME = "dc_4day_forecast"
RESOURCE = "d5c3b48a-a0a9-4d57-a02a-ac0af09a6298"
EFA = [f"EFA_{i}" for i in range(1, 7)]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["created"] = pd.to_datetime(frame["Forecast_Created"]).dt.normalize()
    frame["target"] = pd.to_datetime(frame["Forecast_Target_Date"]).dt.normalize()
    frame["available_from_utc"] = delivery_cutoff_utc(frame["created"] + pd.Timedelta(days=1)).set_axis(frame.index) - pd.Timedelta(seconds=1)  # end of that London day
    for col in EFA:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def asof_features(frame: pd.DataFrame, target_dates=None) -> pd.DataFrame:
    frame = frame.copy()
    frame["cutoff_utc"] = delivery_cutoff_utc(frame["target"]).set_axis(frame.index)
    eligible = frame.loc[frame["available_from_utc"] < frame["cutoff_utc"]]
    latest = eligible.sort_values("created").drop_duplicates(["target", "Service_Type"], keep="last")
    latest = latest.assign(efa_sum=latest[EFA].sum(axis=1), efa_max=latest[EFA].max(axis=1))
    wide = latest.pivot(index="target", columns="Service_Type", values=["efa_sum", "efa_max"])
    wide.columns = [f"dc_{svc.replace('-', '').lower()}_{stat}" for stat, svc in wide.columns]
    meta = latest.groupby("target").agg(source_available_at_utc=("available_from_utc", "max"),
                                         source_created=("created", "max"), cutoff_utc=("cutoff_utc", "first"))
    out = wide.join(meta).reset_index().rename(columns={"target": "delivery_date"})
    out["lead_days"] = (out["delivery_date"] - out["source_created"]).dt.days
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    if target_dates is not None:
        keep = pd.to_datetime(pd.Series(target_dates)).dt.normalize()
        out = out.loc[out["delivery_date"].isin(keep)]
    return out.sort_values("delivery_date").reset_index(drop=True)


def main() -> None:
    raw = fetch_resource(RESOURCE)
    features = asof_features(clean(raw))
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={RESOURCE}"],
                         "Forecast_Created C usable from 00:00 Europe/London on C+1; latest admissible per target")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
