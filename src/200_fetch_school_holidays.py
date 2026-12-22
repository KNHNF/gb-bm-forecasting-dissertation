"""Fetch NESO school holiday percentages and build a national daily share.

Source: https://www.neso.energy/data-portal/school-holiday-percentages (NESO Open Data Licence).
Calendar data known in advance (cutoff_rule label kept for the guard; the file's own
publication date is not used). National share = sum over local authorities of
Multiplier x School_Holiday.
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
    raw = raw.astype({c: "string" for c in raw.columns if raw[c].dtype == object})  # mixed types across yearly files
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

NAME = "school_holidays"
RESOURCES = {
    "2021/22": "48f922ef-b18f-4193-868c-e95c1f271b5c", "2022/23": "8a9a21e2-91d9-40e0-ac99-68f5e3f1a732",
    "2023/24": "4b640366-af9a-4785-b12f-ff2274e369c0", "2024/25": "f2c25078-5721-4abd-b9e3-0fd6d839bb04",
    "2025/26": "73c68bc9-d08b-4173-bfef-6ba1ac0684a9", "2026/27": "5e4bb837-a43b-4709-91e6-ddf8ca9a660a",
}


def national_share(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["delivery_date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    frame["w"] = pd.to_numeric(frame["Multiplier"], errors="coerce") * pd.to_numeric(frame["School_Holiday"], errors="coerce")
    frame = frame.drop_duplicates(["Local_Authority", "delivery_date"], keep="last")
    out = frame.groupby("delivery_date").agg(school_holiday_share=("w", "sum"),
                                             authorities=("Local_Authority", "nunique")).reset_index()
    out["cutoff_utc"] = delivery_cutoff_utc(out["delivery_date"]).set_axis(out.index)
    out["source_available_at_utc"] = pd.NaT
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    out["asof_basis"] = "calendar_known_in_advance"
    return out


def main() -> None:
    raw = pd.concat([fetch_resource(rid).assign(vintage_label=label) for label, rid in RESOURCES.items()], ignore_index=True)
    features = national_share(raw)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={r}" for r in RESOURCES.values()],
                         "calendar known in advance")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
