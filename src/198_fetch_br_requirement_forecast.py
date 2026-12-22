"""Fetch NESO Balancing Reserve day-ahead requirement forecasts (as-of safe daily features).

Source: https://www.neso.energy/data-portal/balancing-reserve-auction-requirement-forecast
(NESO Open Data Licence). Day-ahead archive plus the current day-ahead file.
As-of rule (date-level): 'Forecast produced on' P usable from 00:00 Europe/London on P+1.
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

NAME = "br_requirement_forecast"
RESOURCES = {"dayahead_archive": "b9ce03d0-c189-44ef-92e4-c02e91feb65d",
             "dayahead_current": "019f6fba-4f17-4056-9ef8-31df44ff2e30"}
POS = "Positive Balancing Reserve Requirement MW"
NEG = "Negative Balancing Reserve Requirement MW"


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["produced"] = pd.to_datetime(frame["Forecast produced on"]).dt.normalize()
    frame["target"] = pd.to_datetime(frame["Service Delivery Date"]).dt.normalize()
    frame["available_from_utc"] = delivery_cutoff_utc(frame["produced"] + pd.Timedelta(days=1)).set_axis(frame.index) - pd.Timedelta(seconds=1)  # end of that London day
    frame[POS] = pd.to_numeric(frame[POS], errors="coerce")
    frame[NEG] = pd.to_numeric(frame[NEG], errors="coerce")
    frame["Service Window"] = pd.to_numeric(frame["Service Window"], errors="coerce")
    return frame.drop_duplicates(["target", "Service Window", "produced", "Forecast type"])


def asof_features(frame: pd.DataFrame, target_dates=None) -> pd.DataFrame:
    frame = frame.copy()
    frame["cutoff_utc"] = delivery_cutoff_utc(frame["target"]).set_axis(frame.index)
    eligible = frame.loc[frame["available_from_utc"] < frame["cutoff_utc"]]
    latest = eligible.sort_values("produced").drop_duplicates(["target", "Service Window"], keep="last")
    out = latest.groupby("target").agg(
        br_pos_req_mean_mw=(POS, "mean"), br_pos_req_max_mw=(POS, "max"),
        br_neg_req_mean_mw=(NEG, "mean"), br_neg_req_max_mw=(NEG, "max"),
        windows=("Service Window", "count"), source_available_at_utc=("available_from_utc", "max"),
        cutoff_utc=("cutoff_utc", "first"),
    ).reset_index().rename(columns={"target": "delivery_date"})
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    if target_dates is not None:
        keep = pd.to_datetime(pd.Series(target_dates)).dt.normalize()
        out = out.loc[out["delivery_date"].isin(keep)]
    return out.sort_values("delivery_date").reset_index(drop=True)


def main() -> None:
    raw = pd.concat([fetch_resource(rid).assign(vintage_label=label) for label, rid in RESOURCES.items()], ignore_index=True)
    features = asof_features(clean(raw))
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={r}" for r in RESOURCES.values()],
                         "'Forecast produced on' P usable from 00:00 Europe/London on P+1; latest per window")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
