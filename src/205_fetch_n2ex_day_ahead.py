"""Fetch N2EX GB day-ahead hourly prices from the NESO portal and build D-1 daily features.

Source: https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool
(resource 4f27eea5-7038-4f73-9740-e3e4ad47c26a, from 2021-09-20; `Date`, `Delivery Period`
'HH:MM - HH:MM', `Price` GBP/MWh). The portal lists 24 rows on clock-change days too
(checked 2025-03-30 and 2025-10-26), so hour labels are not DST-aware; daily stats are unaffected.
As-of rule: the auction for day X clears on X-1, but neither the clearing time nor the NESO
upload time is verified, so prices for delivery day X are treated as available only from the
last second of London day X, i.e. used for target D = X+1 (D-1 prices). Same-day (D) prices
are NOT included until the publication time is verified.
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

NAME = "n2ex_day_ahead"
RESOURCE = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
PEAK_HOURS = range(7, 19)  # 07:00-19:00 local, labelled as such


def daily(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    frame["hour"] = frame["Delivery Period"].astype(str).str.slice(0, 2).astype(int)
    frame["price"] = pd.to_numeric(frame["Price"], errors="coerce")
    frame = frame.drop_duplicates(["date", "Delivery Period"], keep="last")
    g = frame.groupby("date")["price"]
    out = pd.DataFrame({"n2ex_mean": g.mean(), "n2ex_max": g.max(), "n2ex_min": g.min(), "n2ex_std": g.std(),
                        "n2ex_n_hours": g.count()})
    out["n2ex_peak_mean"] = frame.loc[frame["hour"].isin(PEAK_HOURS)].groupby("date")["price"].mean()
    out["n2ex_neg_hours"] = frame.loc[frame["price"] < 0].groupby("date")["price"].count()
    out["n2ex_neg_hours"] = out["n2ex_neg_hours"].fillna(0)
    return out


def asof_features(day: pd.DataFrame) -> pd.DataFrame:
    feats = day.add_prefix("d1_").copy()
    feats["d1_n2ex_mean_7d"] = day["n2ex_mean"].rolling("7D", min_periods=4).mean()
    feats["source_date"] = day.index
    feats["delivery_date"] = day.index + pd.Timedelta(days=1)
    feats["source_available_at_utc"] = end_of_london_day_utc(feats["source_date"]).set_axis(feats.index)
    feats["cutoff_utc"] = delivery_cutoff_utc(feats["delivery_date"]).set_axis(feats.index)
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats.reset_index(drop=True)


def main() -> None:
    raw = fetch_resource(RESOURCE)
    features = asof_features(daily(raw))
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={RESOURCE}"],
                         "Delivery day X usable for targets D >= X+1 (clearing/upload time unverified; D prices excluded)")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
