"""Interconnector net flows at D-1, derived from the FUELHH raw data already fetched by src/210 (no new download).

Input: data/external/elexon_fuel_and_wind_raw.parquet (rows with _kind == "fuel", fuelType INT*).
Positive generation = import to GB, negative = export.
As-of rule (same as 210): only D-1 settlement periods whose FUELHH publishTime < the D cut-off (00:00 London).
Features: d1_ic_net_import_mean_mw, d1_ic_net_import_min_mw (per-SP total), d1_ic_export_sp_share,
d1_ic_n_sp, plus d1_ic_net_import_7d_mean (mean of the daily values for D-7..D-1, each with its own as-of rule).
Quarantine: per-link |flow| > 3,000 MW is set to NaN (no GB link exceeds 2,000 MW).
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

NAME = "interconnector_flows"
MAX_ABS = 3_000


def features(raw: pd.DataFrame) -> pd.DataFrame:
    f = raw.loc[(raw["_kind"] == "fuel") & raw["fuelType"].astype(str).str.startswith("INT")].copy()
    f["generation"] = pd.to_numeric(f["generation"], errors="coerce")
    f["quarantined"] = f["generation"].abs() > MAX_ABS
    f.loc[f["quarantined"], "generation"] = np.nan
    f["sdate"] = pd.to_datetime(f["settlementDate"].astype(str).str[:10]).dt.normalize()
    f["publish_utc"] = pd.to_datetime(f["publishTime"], utc=True)
    f["delivery_date"] = f["sdate"] + pd.Timedelta(days=1)
    f["cutoff_utc"] = delivery_cutoff_utc(f["delivery_date"]).to_numpy()
    f = f.loc[f["publish_utc"] < f["cutoff_utc"]]
    f = f.sort_values("publish_utc").drop_duplicates(["sdate", "settlementPeriod", "fuelType"], keep="last")
    sp = f.groupby(["delivery_date", "settlementPeriod"]).agg(net=("generation", "sum"), pub=("publish_utc", "max"), q=("quarantined", "sum"))
    g = sp.groupby(level="delivery_date")
    out = pd.DataFrame({"d1_ic_net_import_mean_mw": g["net"].mean(), "d1_ic_net_import_min_mw": g["net"].min(),
                        "d1_ic_export_sp_share": g["net"].apply(lambda s: float((s < 0).mean())), "d1_ic_n_sp": g.size(),
                        "source_available_at_utc": g["pub"].max(), "n_quarantined": g["q"].sum()}).reset_index()
    out = out.sort_values("delivery_date")
    s = out.set_index("delivery_date")["d1_ic_net_import_mean_mw"].asfreq("D")
    out["d1_ic_net_import_7d_mean"] = out["delivery_date"].map(s.rolling(7, min_periods=5).mean())
    out["cutoff_utc"] = delivery_cutoff_utc(out["delivery_date"]).to_numpy()
    out["source_id"] = "elexon_fuelhh_int_via_210"
    out["cutoff_rule"] = CUTOFF_RULE
    return out.reset_index(drop=True)


def main() -> None:
    raw = pd.read_parquet(EXTERNAL / "elexon_fuel_and_wind_raw.parquet")
    feats = features(raw)
    assert_asof(feats)
    meta = write_outputs(NAME, feats, raw.iloc[0:0], ["derived from data/external/elexon_fuel_and_wind_raw.parquet (FUELHH INT*)"],
                         "D-1 FUELHH INT* periods with publishTime < 00:00 London of D; 7d mean uses daily values for D-7..D-1",
                         {"n_quarantined": int(feats["n_quarantined"].sum())})
    print(meta, flush=True)


if __name__ == "__main__":
    main()
