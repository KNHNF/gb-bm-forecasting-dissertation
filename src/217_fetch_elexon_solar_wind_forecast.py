"""Fetch the Elexon day-ahead wind and solar generation forecast (DGWS, ENTSO-E B1440) for delivery day D.

Source: https://data.elexon.co.uk/bmrs/api/v1/forecast/generation/wind-and-solar/day-ahead?from=cutoff-2h&to=cutoff+26h&processType=day ahead
Rows carry `publishTime` (normally about 16:45 UTC on D-1) per settlement period and psrType (Solar, Wind Onshore, Wind Offshore).
The solar forecast is new signal: embedded solar is invisible in FUELHH and in the WINDFOR transmission wind forecast.
As-of rule: for each delivery date D, settlement period and psrType, keep the latest row with publishTime < the D cut-off
(00:00 Europe/London). Days with < 40 admissible SPs get NaN. History checked back to 2018-04.
Quarantine: quantity < 0 or > 40,000 MW is set to NaN.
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


def fetch_days_checkpointed(fetch_one, days, name: str, workers: int = 6, every: int = 100) -> pd.DataFrame:
    """Fetch per-day frames in parallel with a resumable parquet checkpoint and progress log."""
    from concurrent.futures import ThreadPoolExecutor
    ckpt = EXTERNAL / f"{name}_raw_checkpoint.parquet"
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(ckpt) if ckpt.exists() else pd.DataFrame()
    have = set(done["_fetch_day"].astype(str)) if len(done) else set()
    todo = [d for d in days if d.strftime("%Y-%m-%d") not in have]
    print(f"{name}: {len(have)} days cached, {len(todo)} to fetch", flush=True)
    parts, buffer = [done] if len(done) else [], []
    with ThreadPoolExecutor(workers) as pool:
        for i, (day, frame) in enumerate(zip(todo, pool.map(fetch_one, todo)), 1):
            buffer.append(frame.assign(_fetch_day=day.strftime("%Y-%m-%d")))
            if i % every == 0 or i == len(todo):
                parts.append(pd.concat(buffer, ignore_index=True))
                buffer = []
                pd.concat(parts, ignore_index=True).to_parquet(ckpt, index=False)
                print(f"progress {i}/{len(todo)} {day.date()}", flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

NAME = "elexon_solar_wind_forecast"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
START = "2018-04-01"
MAX_MW = 40_000


def fetch_one(day: pd.Timestamp) -> pd.DataFrame:
    cutoff = delivery_cutoff_utc([day]).iloc[0]
    fmt = "%Y-%m-%dT%H:%MZ"
    q = urllib.parse.urlencode({"from": (cutoff - pd.Timedelta(hours=2)).strftime(fmt), "to": (cutoff + pd.Timedelta(hours=26)).strftime(fmt),
                                "processType": "day ahead", "format": "json"})
    return pd.DataFrame(json.loads(http_get(f"{BASE}/forecast/generation/wind-and-solar/day-ahead?{q}"))["data"])


def features(raw: pd.DataFrame) -> pd.DataFrame:
    f = raw.copy()
    f["date"] = pd.to_datetime(f["settlementDate"]).dt.normalize()
    if "_fetch_day" in f:  # each fetch window also returns edge SPs of neighbouring days; keep only its own day
        f = f.loc[f["date"] == pd.to_datetime(f["_fetch_day"])]
    f["publish_utc"] = pd.to_datetime(f["publishTime"], utc=True)
    f["quantity"] = pd.to_numeric(f["quantity"], errors="coerce")
    f["quarantined"] = (f["quantity"] < 0) | (f["quantity"] > MAX_MW)
    f.loc[f["quarantined"], "quantity"] = np.nan
    f["cutoff_utc"] = delivery_cutoff_utc(f["date"]).to_numpy()
    f = f.loc[f["publish_utc"] < f["cutoff_utc"]]
    f = f.sort_values("publish_utc").drop_duplicates(["date", "settlementPeriod", "psrType"], keep="last")
    piv = f.pivot_table(index=["date", "settlementPeriod"], columns="psrType", values="quantity", aggfunc="first")
    piv = piv.rename(columns={"Solar": "solar", "Wind Onshore": "won", "Wind Offshore": "woff"})
    for c in ["solar", "won", "woff"]:
        if c not in piv:
            piv[c] = np.nan
    piv["wind"] = piv["won"] + piv["woff"]
    g = piv.groupby(level="date")
    out = pd.DataFrame({
        "da_solar_mean_mw": g["solar"].mean(), "da_solar_peak_mw": g["solar"].max(),
        "da_wind_dgws_mean_mw": g["wind"].mean(), "da_wind_dgws_peak_mw": g["wind"].max(),
        "da_wind_offshore_share": g["woff"].sum() / g["wind"].sum(), "da_n_sp": g.size(),
    })
    meta = f.groupby("date").agg(source_available_at_utc=("publish_utc", "max"), n_quarantined=("quarantined", "sum"))
    out = out.join(meta).reset_index().rename(columns={"date": "delivery_date"})
    out.loc[out["da_n_sp"] < 40, [c for c in out.columns if c.startswith("da_") and c != "da_n_sp"]] = np.nan
    out["cutoff_utc"] = delivery_cutoff_utc(out["delivery_date"]).to_numpy()
    out["source_id"] = "elexon_dgws_day_ahead"
    out["cutoff_rule"] = CUTOFF_RULE
    return out


def main() -> None:
    days = list(pd.date_range(START, pd.Timestamp.now(tz=LONDON).tz_localize(None).normalize() + pd.Timedelta(days=1)))
    raw = fetch_days_checkpointed(fetch_one, days, NAME, every=100)
    feats = features(raw)
    assert_asof(feats)
    meta = write_outputs(NAME, feats, raw, [f"{BASE}/forecast/generation/wind-and-solar/day-ahead"],
                         "latest DGWS row per SP/psrType with publishTime < 00:00 London of D; <40 SPs -> NaN",
                         {"n_quarantined": int(feats["n_quarantined"].sum()), "complete_days": int(feats["da_solar_mean_mw"].notna().sum())})
    print(meta, flush=True)


if __name__ == "__main__":
    main()
