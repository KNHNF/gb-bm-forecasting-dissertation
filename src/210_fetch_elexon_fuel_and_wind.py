"""Fetch Elexon half-hourly generation by fuel (FUELHH) and day-ahead wind forecast (WINDFOR), for a wind-error feature.

Sources (Elexon BSC open data):
- FUELHH: https://data.elexon.co.uk/bmrs/api/v1/datasets/FUELHH?settlementDateFrom=&settlementDateTo= (max 1 day)
- WINDFOR earliest (day-ahead): https://data.elexon.co.uk/bmrs/api/v1/forecast/generation/wind/earliest?from=&to=
FUELHH `publishTime` is typically 30 min after the period ends. WINDFOR earliest for delivery day D is
usually published around D-2 03:30 UTC (checked 2026-10-10: publishTime 2026-10-08T03:30Z).
As-of rules:
- Fuel/wind outturn of S = D-1 uses only periods whose `publishTime` < the D cut-off (normally SP1-46),
  like the MID collector; `d1_n_sp` records how many periods were used.
- Day-ahead wind forecast (earliest issue) for delivery D usable when its `publishTime` < the D cut-off.
- Wind error for D-1 = earliest forecast for D-1 minus D-1 outturn (needs D-1 outturn published).
- The *latest* WINDFOR issue is kept only as `audit_wind_latest_mw_NOT_ASOF` (it can post-date the cut-off).
Quarantine: FUELHH generation > 50,000 MW, or < -50 MW for non-interconnector/non-pumped-storage fuels,
is treated as bad and set to NaN. (v1 also quarantined INT*/PS negatives, which are legitimate exports/pumping;
fixed 15 Oct after the sanity check found 378k such rows.)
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

NAME = "elexon_fuel_and_wind"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
START = "2018-04-01"
FUELS = ["WIND", "CCGT", "NUCLEAR", "COAL", "BIOMASS", "PS", "NPSHYD", "OCGT", "OTHER"]
GEN_MIN, GEN_MAX = -50.0, 50_000.0


def fetch_fuel_day(day: pd.Timestamp) -> pd.DataFrame:
    q = urllib.parse.urlencode({"settlementDateFrom": f"{day:%Y-%m-%d}", "settlementDateTo": f"{day:%Y-%m-%d}", "format": "json"})
    return pd.DataFrame(json.loads(http_get(f"{BASE}/datasets/FUELHH?{q}"))["data"]).assign(_kind="fuel")


def fetch_wind_day(day: pd.Timestamp) -> pd.DataFrame:
    q = urllib.parse.urlencode({"from": f"{day:%Y-%m-%d}", "to": f"{day:%Y-%m-%d}", "format": "json"})
    earliest = pd.DataFrame(json.loads(http_get(f"{BASE}/forecast/generation/wind/earliest?{q}"))["data"]).assign(_kind="wind_earliest")
    latest = pd.DataFrame(json.loads(http_get(f"{BASE}/forecast/generation/wind/latest?{q}"))["data"]).assign(_kind="wind_latest")
    return pd.concat([earliest, latest], ignore_index=True)


def fetch_one(day: pd.Timestamp) -> pd.DataFrame:
    return pd.concat([fetch_fuel_day(day), fetch_wind_day(day)], ignore_index=True)


def clean_fuel(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.loc[raw["_kind"] == "fuel"].copy()
    frame["date"] = pd.to_datetime(frame["settlementDate"]).dt.normalize()
    frame["generation"] = pd.to_numeric(frame["generation"], errors="coerce")
    frame["publish_utc"] = pd.to_datetime(frame["publishTime"], utc=True)
    # Interconnectors (INT*) are negative when exporting and pumped storage (PS) when pumping: legitimate.
    can_be_negative = frame["fuelType"].astype(str).str.startswith("INT") | (frame["fuelType"] == "PS")
    bad = ((frame["generation"] < GEN_MIN) & ~can_be_negative) | (frame["generation"] > GEN_MAX)
    frame["gen_quarantined"] = bad
    frame.loc[bad, "generation"] = np.nan
    frame = frame.drop_duplicates(["settlementDate", "settlementPeriod", "fuelType"], keep="last")
    # Only periods published before the next day's cut-off can feed a D-1 feature (normally SP1-46).
    next_cut = delivery_cutoff_utc(frame["date"] + pd.Timedelta(days=1)).set_axis(frame.index)
    return frame.loc[frame["publish_utc"] < next_cut]


def clean_wind(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.loc[raw["_kind"].isin(["wind_earliest", "wind_latest"])].copy()
    frame["date"] = pd.to_datetime(frame["settlementDate"]).dt.normalize()
    frame["generation"] = pd.to_numeric(frame["generation"], errors="coerce")
    frame["publish_utc"] = pd.to_datetime(frame["publishTime"], utc=True)
    return frame.drop_duplicates(["settlementDate", "settlementPeriod", "_kind"], keep="last")


def daily_fuel(frame: pd.DataFrame) -> pd.DataFrame:
    wide = frame.pivot_table(index="date", columns="fuelType", values="generation", aggfunc="mean")
    keep = [f for f in FUELS if f in wide.columns]
    out = wide[keep].add_prefix("fuel_mw_")
    out["fuel_mw_total"] = out.sum(axis=1)
    out["fuel_wind_share"] = out.get("fuel_mw_WIND", 0) / out["fuel_mw_total"].where(out["fuel_mw_total"] != 0)
    out["n_sp"] = frame.groupby("date")["settlementPeriod"].nunique()
    out["n_gen_quarantined"] = frame.groupby("date")["gen_quarantined"].sum()
    out["fuel_available_at_utc"] = frame.groupby("date")["publish_utc"].max()
    return out


def daily_wind_fc(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby(["date", "_kind"])["generation"].mean().unstack("_kind")
    out = pd.DataFrame({"wind_da_earliest_mw": g.get("wind_earliest"), "wind_da_latest_mw": g.get("wind_latest")})
    out["wind_fc_available_at_utc"] = frame.groupby("date")["publish_utc"].min()  # earliest publish
    return out


def asof_features(fuel: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    """Outturn of S = D-1 (if published before the D cut-off) plus the day-ahead wind forecast for D."""
    fuel_cols = [c for c in fuel.columns if c.startswith("fuel_") and c != "fuel_available_at_utc"] + ["n_sp", "n_gen_quarantined"]
    d1 = fuel[fuel_cols + ["fuel_available_at_utc"]].copy()
    d1.index = d1.index + pd.Timedelta(days=1)
    d1 = d1.rename(columns={c: f"d1_{c}" for c in fuel_cols}).rename(columns={"fuel_available_at_utc": "d1_available_at_utc"})
    fc = wind[["wind_da_earliest_mw", "wind_da_latest_mw", "wind_fc_available_at_utc"]]
    out = pd.DataFrame(index=d1.index.union(fc.index).sort_values()).join(d1).join(fc)
    out["cutoff_utc"] = delivery_cutoff_utc(out.index.to_series()).set_axis(out.index)
    d1_cols = [f"d1_{c}" for c in fuel_cols]
    ok_out = out["d1_available_at_utc"].notna() & (out["d1_available_at_utc"] < out["cutoff_utc"])
    out.loc[~ok_out, d1_cols] = np.nan
    ok_fc = out["wind_fc_available_at_utc"].notna() & (out["wind_fc_available_at_utc"] < out["cutoff_utc"])
    out.loc[~ok_fc, ["wind_da_earliest_mw", "wind_da_latest_mw"]] = np.nan
    # wind_da_latest is the last issued forecast (often after the cut-off), so keep it only for audit, never as a feature.
    out = out.rename(columns={"wind_da_latest_mw": "audit_wind_latest_mw_NOT_ASOF"})
    out["audit_wind_latest_mw_NOT_ASOF"] = wind["wind_da_latest_mw"].reindex(out.index)
    out["wind_da_error_d1_mw"] = (wind["wind_da_earliest_mw"] - fuel.get("fuel_mw_WIND")).reindex(out.index - pd.Timedelta(days=1)).to_numpy()
    out.loc[~ok_out, "wind_da_error_d1_mw"] = np.nan
    avail = pd.concat([out["d1_available_at_utc"].where(ok_out), out["wind_fc_available_at_utc"].where(ok_fc)], axis=1).max(axis=1)
    out["source_available_at_utc"] = avail
    out = out.loc[ok_out | ok_fc].copy()
    out.index.name = "delivery_date"
    out["source_id"] = NAME
    out["cutoff_rule"] = CUTOFF_RULE
    return out.reset_index()


def main() -> None:
    days = list(pd.date_range(START, pd.Timestamp.now().normalize() - pd.Timedelta(days=1)))
    raw = fetch_days_checkpointed(fetch_one, days, NAME, every=50)
    fuel = daily_fuel(clean_fuel(raw))
    wind = daily_wind_fc(clean_wind(raw))
    features = asof_features(fuel, wind)
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"{BASE}/datasets/FUELHH", f"{BASE}/forecast/generation/wind/{{earliest,latest}}"],
                         "Fuel outturn for S usable for D >= S+1 (publish ~period end + 30m); day-ahead wind for D usable if publishTime < cut-off",
                         {"n_gen_quarantined": int(clean_fuel(raw)["gen_quarantined"].sum()),
                          "wind_fc_days": int(wind["wind_da_earliest_mw"].notna().sum())})
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
