"""Fetch NESO Wind BOA volumes (wind curtailment) and build lagged daily features.

Source: https://www.neso.energy/data-portal/wind-bmu-boa-volumes (NESO Open Data Licence),
one resource per financial year 2018/19 onward. BOA_Volume < 0 is curtailment (bid acceptances).
As-of rule: outturn with an unverified publication lag, so data for date S is treated as usable
only for targets D >= S + LAG_DAYS (default 14), i.e. available from the last second of London
day S + LAG_DAYS - 1.
Scotland split (best effort, auditable): Generator_Full_Name is matched to the NESO TEC register
`Project Name` after normalisation; units whose register HOST TO is SHET or SPT are tagged
Scotland. OFTO-hosted and unmatched units stay 'unassigned', so the Scotland figure is a LOWER
BOUND. The unit mapping is written to data/external/wind_boa_unit_region_map.csv for review.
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

NAME = "wind_boa_curtailment"
PACKAGE = "wind-bmu-boa-volumes"
TEC_RESOURCE = "17becbab-e3e8-473f-b303-3806f43a6a10"
LAG_DAYS = 14
SCOTLAND_TO = {"SHET", "SPT"}


def package_resources(package: str) -> dict:
    meta = json.loads(http_get(f"https://api.neso.energy/api/3/action/package_show?id={package}"))["result"]
    return {r["name"]: r["id"] for r in meta["resources"] if r.get("datastore_active")}


def normalise_name(name) -> str:
    import re
    text = str(name).lower()
    text = re.sub(r"\(.*?\)|wind ?farm|windfarm|offshore|extension|phase|ltd|limited|\b(i+|\d+)\b", "", text)
    return re.sub(r"[^a-z]", "", text)


def region_map(units: pd.DataFrame, tec: pd.DataFrame) -> pd.DataFrame:
    tec = tec.assign(key=tec["Project Name"].map(normalise_name))
    host = tec.groupby("key")["HOST TO"].agg(lambda x: "/".join(sorted(set(map(str, x)))))
    units = units.drop_duplicates("Generator_Name").copy()
    units["key"] = units["Generator_Full_Name"].map(normalise_name)
    units["tec_host_to"] = units["key"].map(host)
    units["region"] = np.where(units["tec_host_to"].isin(SCOTLAND_TO), "scotland",
                               np.where(units["tec_host_to"] == "NGET", "england_wales", "unassigned"))
    units["mapping_method"] = "tec_register_name_match"
    return units[["Generator_Name", "Generator_Full_Name", "tec_host_to", "region", "mapping_method"]]


def daily_curtailment(raw: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    frame["vol"] = pd.to_numeric(frame["BOA_Volume"], errors="coerce").fillna(0.0)
    frame["curt"] = frame["vol"].clip(upper=0).abs()
    frame = frame.merge(mapping[["Generator_Name", "region"]], on="Generator_Name", how="left")
    frame["region"] = frame["region"].fillna("unassigned")
    daily = frame.groupby("date").agg(wind_boa_net_mwh=("vol", "sum"), wind_curtail_mwh=("curt", "sum"),
                                      wind_curtail_units=("Generator_Name", "nunique"))
    by_region = frame.pivot_table(index="date", columns="region", values="curt", aggfunc="sum", fill_value=0.0)
    for region in ["scotland", "england_wales", "unassigned"]:
        daily[f"wind_curtail_{region}_mwh"] = by_region[region] if region in by_region else 0.0
    full = pd.date_range(daily.index.min(), daily.index.max())
    daily = daily.reindex(full).fillna({c: 0.0 for c in daily.columns})  # no BOA rows on a day = no curtailment
    daily.index.name = "date"
    return daily


def asof_features(daily: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    base = daily.copy()
    roll = base[["wind_curtail_mwh", "wind_curtail_scotland_mwh"]].rolling(7, min_periods=7).sum().add_suffix("_7d")
    feats = base.join(roll).add_prefix(f"lag{lag_days}_")
    feats["source_date"] = base.index
    feats["delivery_date"] = base.index + pd.Timedelta(days=lag_days)
    feats["source_available_at_utc"] = end_of_london_day_utc(feats["delivery_date"] - pd.Timedelta(days=1)).set_axis(feats.index)
    feats["cutoff_utc"] = delivery_cutoff_utc(feats["delivery_date"]).set_axis(feats.index)
    feats["lead_days"] = lag_days
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats.reset_index(drop=True)


def main() -> None:
    resources = package_resources(PACKAGE)
    raw = pd.concat([fetch_resource(rid).assign(vintage_label=label) for label, rid in sorted(resources.items())], ignore_index=True)
    tec = fetch_resource(TEC_RESOURCE)
    mapping = region_map(raw[["Generator_Name", "Generator_Full_Name"]], tec)
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(EXTERNAL / "wind_boa_unit_region_map.csv", index=False)
    daily = daily_curtailment(raw, mapping)
    features = asof_features(daily)
    assert_asof(features)
    total = float(daily["wind_curtail_mwh"].sum())
    coverage = {f"curtail_share_{r}": round(float(daily[f"wind_curtail_{r}_mwh"].sum()) / total, 4) for r in ["scotland", "england_wales", "unassigned"]}
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={r}" for r in resources.values()] + [f"{API}?resource_id={TEC_RESOURCE}"],
                         f"Date S usable for targets D >= S+{LAG_DAYS} (publication lag unverified); Scotland split is a lower bound",
                         {"lag_days": LAG_DAYS, "region_mapping": "TEC register HOST TO via normalised name match", **coverage})
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
