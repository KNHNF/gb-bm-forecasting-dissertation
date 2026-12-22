"""Fetch Elexon system prices (SSP/SBP) and net imbalance volume (DISEBSP), half-hourly from 2018.

Source: https://data.elexon.co.uk/bmrs/api/v1/balancing/settlement/system-prices/{date}
(Elexon BSC open data). Each period carries `createdDateTime` (latest stored version).
Publication/revision check: first versions appear ~50 min after the period starts; periods are
recalculated on S+1 (observed up to ~23:45 UTC on S+1), so as with EBOCF the safe rule is D-3:
settlement date S usable for targets D >= S+3. Days whose latest version is after the rule time
are flagged (`created_after_rule`).
Quarantine: |SSP| or |SBP| >= 9,999 GBP/MWh is treated as a placeholder/bad value (set to NaN,
counted in `n_price_quarantined`), mirroring the DISBSAD 99,999 handling. Genuine scarcity
spikes up to a few thousand GBP/MWh are kept.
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

NAME = "elexon_system_prices"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
START = "2018-04-01"
LAG_DAYS = 3
PRICE_LIMIT = 9_999.0


def fetch_one(day: pd.Timestamp) -> pd.DataFrame:
    data = json.loads(http_get(f"{BASE}/balancing/settlement/system-prices/{day:%Y-%m-%d}?format=json"))["data"]
    return pd.DataFrame(data)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["settlementDate"]).dt.normalize()
    for col in ["systemSellPrice", "systemBuyPrice", "netImbalanceVolume", "totalAcceptedOfferVolume", "totalAcceptedBidVolume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    bad = (frame["systemSellPrice"].abs() >= PRICE_LIMIT) | (frame["systemBuyPrice"].abs() >= PRICE_LIMIT)
    frame["price_quarantined"] = bad
    frame.loc[bad, ["systemSellPrice", "systemBuyPrice"]] = np.nan
    frame["created_utc"] = pd.to_datetime(frame["createdDateTime"], utc=True)
    return frame.drop_duplicates(["settlementDate", "settlementPeriod"], keep="last")


def daily(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby("date")
    out = pd.DataFrame({
        "ssp_mean": g["systemSellPrice"].mean(), "ssp_max": g["systemSellPrice"].max(), "ssp_min": g["systemSellPrice"].min(),
        "ssp_std": g["systemSellPrice"].std(), "sbp_mean": g["systemBuyPrice"].mean(), "sbp_max": g["systemBuyPrice"].max(),
        "niv_sum_mwh": g["netImbalanceVolume"].sum(), "niv_abs_mean_mwh": g["netImbalanceVolume"].apply(lambda s: s.abs().mean()),
        "niv_short_share": g["netImbalanceVolume"].apply(lambda s: (s > 0).mean()),
        "offer_vol_mwh": g["totalAcceptedOfferVolume"].sum(), "bid_vol_mwh": g["totalAcceptedBidVolume"].sum(),
        "n_sp": g["settlementPeriod"].nunique(), "n_price_quarantined": g["price_quarantined"].sum(),
        "max_created_utc": g["created_utc"].max()})
    return out


def asof_features(day: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    full = day.reindex(pd.date_range(day.index.min(), day.index.max()))
    vals = [c for c in full.columns if c != "max_created_utc"]
    feats = full[vals].add_prefix(f"d{lag_days}_")
    feats[f"d{lag_days}_ssp_mean_7d"] = full["ssp_mean"].rolling(7, min_periods=4).mean()
    feats["source_date"] = full.index
    feats["delivery_date"] = full.index + pd.Timedelta(days=lag_days)
    feats["source_available_at_utc"] = end_of_london_day_utc(feats["delivery_date"] - pd.Timedelta(days=1)).set_axis(feats.index)
    feats.loc[full["n_sp"].isna(), "source_available_at_utc"] = pd.NaT
    feats["cutoff_utc"] = delivery_cutoff_utc(feats["delivery_date"]).set_axis(feats.index)
    feats["max_created_utc"] = full["max_created_utc"]
    feats["created_after_rule"] = feats["max_created_utc"] > feats["source_available_at_utc"]
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats.reset_index(drop=True)


def main() -> None:
    days = list(pd.date_range(START, pd.Timestamp.now().normalize() - pd.Timedelta(days=1)))
    raw = fetch_days_checkpointed(fetch_one, days, NAME)
    frame = clean(raw)
    day = daily(frame)
    features = asof_features(day)
    assert_asof(features)
    lag_h = ((frame["created_utc"] - pd.to_datetime(frame["startTime"], utc=True)).dt.total_seconds() / 3600)
    extra = {"lag_days": LAG_DAYS, "n_price_quarantined": int(frame["price_quarantined"].sum()),
             "created_lag_hours_p50": round(float(lag_h.median()), 2), "created_lag_hours_p99": round(float(lag_h.quantile(.99)), 2),
             "share_days_created_after_rule": round(float(features["created_after_rule"].mean()), 4)}
    meta = write_outputs(NAME, features, raw, [f"{BASE}/balancing/settlement/system-prices/{{date}}"],
                         f"Settlement date S usable for targets D >= S+{LAG_DAYS}; |price|>={PRICE_LIMIT:.0f} quarantined", extra)
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
