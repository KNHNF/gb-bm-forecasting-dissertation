"""Fetch Elexon Market Index Data (MID: price and volume per settlement period) and build as-of daily features.

Source: https://data.elexon.co.uk/bmrs/api/v1/datasets/MID (Elexon BMRS, BSC open data licence),
providers APXMIDP and N2EXMIDP, from 2018-04-01; requested in 7-day windows.
As-of rule (lag >= 1 day): MID has no publishTime, so each period is treated as available
SP_PUBLISH_DELAY (60 min) after its start, i.e. 30 min after the period ends. For target D the
D-1 features use only D-1 periods available before the D cut-off (normally SP1-SP46), and the
D-2 features use the complete D-2 day.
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

NAME = "elexon_mid"
MID_URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/MID"
START = "2018-04-01"
SP_PUBLISH_DELAY = pd.Timedelta(minutes=60)


def fetch_mid(start: str = START, end: str | None = None) -> pd.DataFrame:
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now().normalize()
    frames, cursor = [], pd.Timestamp(start)
    while cursor <= end_ts:
        stop = min(cursor + pd.Timedelta(days=6), end_ts)
        query = urllib.parse.urlencode({"from": cursor.strftime("%Y-%m-%d"), "to": stop.strftime("%Y-%m-%d"), "format": "json"})
        data = json.loads(http_get(f"{MID_URL}?{query}"))["data"]
        if data:
            frames.append(pd.DataFrame(data))
        cursor = stop + pd.Timedelta(days=1)
        time.sleep(0.1)
    raw = pd.concat(frames, ignore_index=True)
    return raw.drop_duplicates(["settlementDate", "settlementPeriod", "dataProvider"])


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["start_utc"] = pd.to_datetime(frame["startTime"], utc=True)
    frame["date"] = pd.to_datetime(frame["settlementDate"]).dt.normalize()
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
    frame["available_from_utc"] = frame["start_utc"] + SP_PUBLISH_DELAY
    frame["pv"] = frame["price"] * frame["volume"]
    per_sp = frame.groupby(["date", "settlementPeriod"]).agg(volume=("volume", "sum"), pv=("pv", "sum"),
                                                              available_from_utc=("available_from_utc", "max")).reset_index()
    per_sp["vwap"] = per_sp["pv"] / per_sp["volume"].where(per_sp["volume"] > 0)
    return per_sp


def _agg(rows: pd.DataFrame, prefix: str) -> pd.DataFrame:
    g = rows.groupby("date")
    out = pd.DataFrame({f"{prefix}_volume_mwh": g["volume"].sum(),
                        f"{prefix}_vwap": g["pv"].sum() / g["volume"].sum().where(g["volume"].sum() > 0),
                        f"{prefix}_sp_vwap_max": g["vwap"].max(), f"{prefix}_sp_vwap_min": g["vwap"].min(),
                        f"{prefix}_n_sp": g["settlementPeriod"].nunique(),
                        f"{prefix}_available_at_utc": g["available_from_utc"].max()})
    return out


def asof_features(per_sp: pd.DataFrame, targets=None) -> pd.DataFrame:
    if targets is None:
        targets = pd.date_range(per_sp["date"].min() + pd.Timedelta(days=2), per_sp["date"].max() + pd.Timedelta(days=1))
    targets = pd.DatetimeIndex(pd.to_datetime(pd.Series(targets)).dt.normalize())
    cut = delivery_cutoff_utc(targets).set_axis(targets)
    d1 = per_sp.assign(delivery_date=per_sp["date"] + pd.Timedelta(days=1))
    d1 = d1.loc[d1["delivery_date"].isin(targets)]
    d1 = d1.loc[d1["available_from_utc"] < d1["delivery_date"].map(cut)]
    d2 = per_sp.assign(delivery_date=per_sp["date"] + pd.Timedelta(days=2))
    d2 = d2.loc[d2["delivery_date"].isin(targets)]
    a1 = _agg(d1, "mid_d1")
    a1.index = a1.index + pd.Timedelta(days=1)
    a2 = _agg(d2, "mid_d2")
    a2.index = a2.index + pd.Timedelta(days=2)
    out = pd.DataFrame(index=targets).join(a1).join(a2)
    out["cutoff_utc"] = cut
    out["source_available_at_utc"] = out[["mid_d1_available_at_utc", "mid_d2_available_at_utc"]].max(axis=1)
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    out.index.name = "delivery_date"
    return out.reset_index().dropna(subset=["source_available_at_utc"])


def main() -> None:
    raw = fetch_mid()
    features = asof_features(clean(raw))
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{MID_URL}?from={START}&to=<7-day windows>&format=json"],
                         "SP available 60 min after start (no publishTime); D-1 SPs only if available before cut-off; D-2 full day")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
