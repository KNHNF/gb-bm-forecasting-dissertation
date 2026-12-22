"""Fetch NESO Constraint Breakdown (thermal, voltage, inertia, largest-loss) and build lagged daily features.

Source: https://www.neso.energy/data-portal/constraint-breakdown (NESO Open Data Licence),
yearly resources from 2017/18. Columns: `Thermal/Voltage/Increasing system inertia/
Reducing largest loss` cost and volume. Daily from 2017-04-01.
As-of rule: published with the Daily Balancing Costs package (same activity cadence: gaps of
several days, up to ~15). Publication lag is unverified at daily granularity, so date S is
usable only for targets D >= S + LAG_DAYS (default 14).
Reconciliation: the four cost components sum to the NESO `Constraints` component of the daily
target (spot-checked Sep/Oct 2026); residual vs total daily cost is the non-constraint share.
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

NAME = "neso_constraint_breakdown"
PACKAGE = "constraint-breakdown"
LAG_DAYS = 14
COST_COLS = {
    "Thermal constraints cost": "thermal",
    "Voltage constraints cost": "voltage",
    "Increasing system inertia cost": "inertia",
    "Reducing largest loss cost": "largest_loss",
}
VOL_COLS = {
    "Thermal constraints volume": "thermal",
    "Voltage constraints volume": "voltage",
    "Increasing system inertia volume": "inertia",
    "Reducing largest loss volume": "largest_loss",
}


def package_resources(package: str) -> dict:
    meta = json.loads(http_get(f"https://api.neso.energy/api/3/action/package_show?id={package}"))["result"]
    return {r["name"]: r["id"] for r in meta["resources"] if r.get("datastore_active")}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["Date"], format="ISO8601").dt.normalize()
    for src, name in COST_COLS.items():
        frame[f"cost_{name}"] = pd.to_numeric(frame[src], errors="coerce").fillna(0.0)
    for src, name in VOL_COLS.items():
        frame[f"vol_{name}"] = pd.to_numeric(frame[src], errors="coerce").fillna(0.0)
    frame["cost_constraint_total"] = frame[[f"cost_{n}" for n in COST_COLS.values()]].sum(axis=1)
    frame["share_thermal"] = frame["cost_thermal"] / frame["cost_constraint_total"].where(frame["cost_constraint_total"] != 0)
    return frame.drop_duplicates("date", keep="last").sort_values("date")


def asof_features(frame: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    cols = [c for c in frame.columns if c.startswith(("cost_", "vol_", "share_"))]
    daily = frame.set_index("date")[cols].sort_index()
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max())).fillna(
        {c: 0.0 for c in cols if c != "share_thermal"})
    roll = full[["cost_constraint_total", "cost_thermal"]].rolling(7, min_periods=7).sum().add_suffix("_7d")
    feats = full.join(roll).add_prefix(f"lag{lag_days}_")
    feats["source_date"] = full.index
    feats["delivery_date"] = full.index + pd.Timedelta(days=lag_days)
    feats["source_available_at_utc"] = end_of_london_day_utc(feats["delivery_date"] - pd.Timedelta(days=1)).set_axis(feats.index)
    feats["cutoff_utc"] = delivery_cutoff_utc(feats["delivery_date"]).set_axis(feats.index)
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats.reset_index(drop=True)


def reconcile(frame: pd.DataFrame, target_path: Path) -> pd.DataFrame:
    if not target_path.exists():
        return pd.DataFrame()
    target = pd.read_parquet(target_path)
    target["date"] = pd.to_datetime(target["date"]).dt.normalize()
    both = frame.merge(target, on="date", how="inner")
    both["year"] = both["date"].dt.year
    rows = []
    for key, g in list(both.groupby("year")) + [("ALL", both)]:
        rows.append({"period": key, "days": len(g),
                     "constraint_bn": g["cost_constraint_total"].sum() / 1e9,
                     "neso_constraints_bn": g["neso_constraints_gbp"].sum() / 1e9 if "neso_constraints_gbp" in g else None,
                     "neso_total_bn": g["neso_daily_cost_gbp"].sum() / 1e9,
                     "ratio_vs_neso_constraints": g["cost_constraint_total"].sum() / g["neso_constraints_gbp"].sum() if "neso_constraints_gbp" in g and g["neso_constraints_gbp"].sum() else None,
                     "pearson_vs_constraints": g["cost_constraint_total"].corr(g["neso_constraints_gbp"]) if "neso_constraints_gbp" in g else None,
                     "pearson_vs_total": g["cost_constraint_total"].corr(g["neso_daily_cost_gbp"]),
                     "share_of_total": g["cost_constraint_total"].sum() / g["neso_daily_cost_gbp"].sum()})
    return pd.DataFrame(rows)


def main() -> None:
    resources = package_resources(PACKAGE)
    raw = pd.concat([fetch_resource(rid).assign(vintage_label=label) for label, rid in sorted(resources.items())], ignore_index=True)
    frame = clean(raw)
    features = asof_features(frame)
    assert_asof(features)
    target = ROOT / "data" / "processed" / "neso_daily_target.parquet"
    rec = reconcile(frame, target)
    if len(rec):
        EXTERNAL.mkdir(parents=True, exist_ok=True)
        rec.to_csv(EXTERNAL / f"{NAME}_reconciliation.csv", index=False)
    meta = write_outputs(NAME, features, raw, [f"{API}?resource_id={r}" for r in resources.values()],
                         f"Date S usable for targets D >= S+{LAG_DAYS} (same publish cadence as Daily Balancing Costs; lag unverified)",
                         {"lag_days": LAG_DAYS, "reconciliation_all": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in rec.iloc[-1].drop("period").items()} if len(rec) else None})
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
