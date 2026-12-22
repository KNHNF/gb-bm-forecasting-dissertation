"""Fetch NESO Monthly BSUoS Forecast Summary vintages (expert benchmark) and map them to daily targets.

Source: https://www.neso.energy/data-portal/bsuos-monthly-forecast (NESO Open Data Licence).
Each monthly "Forecast Summary" CSV is one vintage; the forecast total for a month (GBP m;
`Total (£m)` before mid-2022, `Balancing Costs (Central) £m` afterwards, see `total_basis`)
is divided by the days in the month to give an expert daily cost benchmark.
As-of rule: a vintage is available from its CKAN upload time (max of `created` and
`last_modified`, UTC). Cautious rule: files uploaded on or before 2021-01-07 were bulk
back-loaded that day, so their true publication dates are unknown and they are treated as
available only from the upload timestamp (first usable target 2021-01-08). For target D the
latest vintage available before the D cut-off that contains D's month is used. Scenario files
(5/10/15 percent) and the "Including new services" variant are excluded.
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

NAME = "bsuos_forecast_vintages"
PACKAGE = "bsuos-monthly-forecast"
BACKFILL_DATE = pd.Timestamp("2021-01-07")
TOTAL_COLUMNS = ["Balancing Costs (Central) £m", "Total (£m)"]
VOLUME_COLUMNS = ["Estimated BSUoS Volume (TWh)", "Demand"]


def list_vintages() -> list[dict]:
    meta = json.loads(http_get(f"https://api.neso.energy/api/3/action/package_show?id={PACKAGE}"))["result"]
    keep = []
    for res in meta["resources"]:
        name = res["name"].lower()
        if "forecast" not in name or res.get("format", "").upper() != "CSV":
            continue
        if "percent" in name or "new services" in name:
            continue
        keep.append(res)
    return keep


def fetch_vintage(res: dict) -> pd.DataFrame:
    frame = fetch_resource(res["id"]) if res.get("datastore_active") else pd.DataFrame()
    if frame.drop(columns=["source_resource_id"], errors="ignore").empty:
        frame = pd.read_csv(io.BytesIO(http_get(res["url"])), encoding="utf-8-sig")
        frame["source_resource_id"] = res["id"]
    frame["vintage_name"] = res["name"]
    frame["vintage_created_utc"] = res.get("created")
    frame["vintage_modified_utc"] = res.get("last_modified") or res.get("created")
    return frame


def parse_month(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip()
    a = pd.to_datetime(text, format="%b-%y", errors="coerce")
    b = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    c = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    return a.fillna(b).fillna(c).dt.to_period("M").dt.to_timestamp()


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["month"] = parse_month(frame["Month"])
    total = pd.Series(np.nan, index=frame.index)
    basis = pd.Series(pd.NA, index=frame.index, dtype="string")
    for col in TOTAL_COLUMNS:
        if col in frame:
            vals = pd.to_numeric(frame[col], errors="coerce")
            fill = total.isna() & vals.notna()
            total[fill], basis[fill] = vals[fill], col
    volume = pd.Series(np.nan, index=frame.index)
    for col in VOLUME_COLUMNS:
        if col in frame:
            volume = volume.fillna(pd.to_numeric(frame[col], errors="coerce"))
    frame["fc_month_total_gbpm"], frame["total_basis"], frame["fc_month_volume_twh"] = total, basis, volume
    created = pd.to_datetime(frame["vintage_created_utc"], utc=True, format="ISO8601")
    modified = pd.to_datetime(frame["vintage_modified_utc"], utc=True, format="ISO8601")
    frame["available_from_utc"] = pd.concat([created, modified], axis=1).max(axis=1)
    frame["backfill_vintage"] = created.dt.tz_localize(None).dt.normalize() <= BACKFILL_DATE
    return frame.dropna(subset=["month", "fc_month_total_gbpm"])


def asof_features(frame: pd.DataFrame, targets=None) -> pd.DataFrame:
    if targets is None:
        last_upload = frame["available_from_utc"].max().tz_convert(None).normalize()
        horizon_end = min(frame["month"].max() + pd.offsets.MonthEnd(0), last_upload + pd.offsets.MonthEnd(2))
        targets = pd.date_range(frame["available_from_utc"].min().tz_convert(None).normalize() + pd.Timedelta(days=1), horizon_end)
    targets = pd.DatetimeIndex(pd.to_datetime(pd.Series(targets)).dt.normalize())
    cut = delivery_cutoff_utc(targets).set_axis(targets)
    rows = frame.sort_values("available_from_utc")
    out = []
    for target in targets:
        cand = rows.loc[(rows["month"] == target.to_period("M").to_timestamp()) & (rows["available_from_utc"] < cut[target])]
        if cand.empty:
            continue
        best = cand.iloc[-1]
        days = target.days_in_month
        out.append({"delivery_date": target, "cutoff_utc": cut[target], "source_available_at_utc": best["available_from_utc"],
                    "bsuos_fc_month_total_gbpm": best["fc_month_total_gbpm"],
                    "bsuos_fc_daily_cost_gbpm": best["fc_month_total_gbpm"] / days,
                    "bsuos_fc_month_volume_twh": best["fc_month_volume_twh"], "total_basis": best["total_basis"],
                    "vintage_name": best["vintage_name"], "backfill_vintage": bool(best["backfill_vintage"]),
                    "vintage_age_days": (cut[target] - best["available_from_utc"]).days})
    feats = pd.DataFrame(out)
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats


def main() -> None:
    vintages = list_vintages()
    raw = pd.concat([fetch_vintage(v) for v in vintages], ignore_index=True)
    features = asof_features(clean(raw))
    assert_asof(features)
    meta = write_outputs(NAME, features, raw, [f"https://api.neso.energy/api/3/action/package_show?id={PACKAGE}"] + [v["url"] for v in vintages],
                         "Vintage usable from CKAN upload time (max created/last_modified, UTC); uploads <= 2021-01-07 are backfill so first usable target 2021-01-08",
                         {"vintages": len(vintages)})
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
