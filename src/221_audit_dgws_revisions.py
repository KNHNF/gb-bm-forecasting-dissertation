"""Audit src/217 (DGWS day-ahead wind/solar forecast) for revision leakage against the raw /datasets/DGWS stream.

The /forecast/generation/wind-and-solar/day-ahead endpoint used by 217 returns one row per SP/psrType and no revision number.
/datasets/DGWS returns every issue with its own publishTime, documentId and documentRevisionNumber.
For a stratified sample of delivery days (6 per year 2018-2026, spread over the seasons; fixed seed) this script:
1. fetches every DGWS issue with publishTime in [cut-off - 48 h, cut-off + 30 h] for settlementDate D;
2. builds the as-of reference: per SP/psrType, the latest Day-ahead issue with publishTime < the D cut-off
   (and also the first such issue);
3. compares the values 217 stored (data/external/elexon_solar_wind_forecast_raw.parquet, _fetch_day == D) with that reference,
   and checks whether 217 values match any Day-ahead issue published at/after the cut-off.
Outputs: results/221_dgws_revision_audit.csv (per day), data/external/dgws_revision_audit_raw.parquet, and a console verdict.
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

NAME = "dgws_revision_audit"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
RESULTS = ROOT / "results"


def sample_days(seed: int = 221) -> list[pd.Timestamp]:
    rng = np.random.default_rng(seed)
    days = []
    for year in range(2018, 2027):
        months = [5, 8, 11, 2, 4, 7] if year == 2018 else [1, 3, 5, 7, 9, 11]
        for m in months:
            if (year == 2018 and m < 4) or (year == 2026 and m > 9):
                continue
            yy = year + 1 if (year == 2018 and m == 2) else year
            days.append(pd.Timestamp(yy, m, int(rng.integers(1, 28))))
    return days


def fetch_issues(day: pd.Timestamp) -> pd.DataFrame:
    cutoff = delivery_cutoff_utc([day]).iloc[0]
    fmt = "%Y-%m-%dT%H:%MZ"
    q = urllib.parse.urlencode({"publishDateTimeFrom": (cutoff - pd.Timedelta(hours=48)).strftime(fmt),
                                "publishDateTimeTo": (cutoff + pd.Timedelta(hours=30)).strftime(fmt), "format": "json"})
    f = pd.DataFrame(json.loads(http_get(f"{BASE}/datasets/DGWS?{q}"))["data"])
    if f.empty:
        return f
    f = f.loc[f["settlementDate"] == day.strftime("%Y-%m-%d")].copy()
    f["audit_day"] = day.strftime("%Y-%m-%d")
    return f


def compare(issues: pd.DataFrame, stored: pd.DataFrame, day: pd.Timestamp) -> dict:
    cutoff = delivery_cutoff_utc([day]).iloc[0]
    key = ["settlementPeriod", "psrType"]
    da = issues.loc[issues["processType"].str.lower() == "day ahead"].copy()
    da["pub"] = pd.to_datetime(da["publishTime"], utc=True)
    da["quantity"] = pd.to_numeric(da["quantity"], errors="coerce")
    before = da.loc[da["pub"] < cutoff].sort_values(["pub", "documentRevisionNumber"])
    after = da.loc[da["pub"] >= cutoff]
    ref_latest = before.drop_duplicates(key, keep="last").set_index(key)["quantity"]
    ref_first = before.drop_duplicates(key, keep="first").set_index(key)["quantity"]
    s = stored.copy()
    s["pub"] = pd.to_datetime(s["publishTime"], utc=True)
    s["quantity"] = pd.to_numeric(s["quantity"], errors="coerce")
    s = s.loc[s["pub"] < cutoff].sort_values("pub").drop_duplicates(key, keep="last").set_index(key)["quantity"]
    both = pd.concat({"stored": s, "ref": ref_latest, "first": ref_first}, axis=1)
    matched = both.dropna(subset=["stored", "ref"])
    late = after.set_index(key)["quantity"] if len(after) else pd.Series(dtype=float)
    differs = (matched["stored"] - matched["ref"]).abs() > 0.01
    late_match = 0
    if differs.any() and len(late):
        dl = matched.loc[differs].join(late.rename("late"), how="inner")
        late_match = int(((dl["stored"] - dl["late"]).abs() <= 0.01).sum())
    return {"delivery_date": day.date().isoformat(), "cutoff_utc": cutoff.isoformat(), "da_issues_before": int(before["pub"].nunique()),
            "da_issues_after_cutoff": int(after["pub"].nunique()), "max_revision_number": int(da["documentRevisionNumber"].max()) if len(da) else None,
            "rows_compared": int(len(matched)), "rows_stored_ne_asof_latest": int(differs.sum()),
            "rows_first_ne_latest": int(((both["first"] - both["ref"]).abs() > 0.01).sum()),
            "rows_stored_equal_post_cutoff_issue": late_match,
            "max_abs_diff_mw": float((matched["stored"] - matched["ref"]).abs().max()) if len(matched) else None,
            "stored_rows_missing_in_ref": int(both["stored"].notna().sum() - len(matched))}


def main() -> None:
    stored_all = pd.read_parquet(EXTERNAL / "elexon_solar_wind_forecast_raw.parquet")
    rows, raws = [], []
    for day in sample_days():
        issues = fetch_issues(day)
        raws.append(issues)
        stored = stored_all.loc[(stored_all["_fetch_day"] == day.strftime("%Y-%m-%d")) & (stored_all["settlementDate"] == day.strftime("%Y-%m-%d"))]
        rows.append(compare(issues, stored, day) if len(issues) else {"delivery_date": day.date().isoformat(), "rows_compared": 0})
        print(rows[-1], flush=True)
        time.sleep(0.2)
    rep = pd.DataFrame(rows).assign(cutoff_rule=CUTOFF_RULE)
    RESULTS.mkdir(exist_ok=True)
    rep.to_csv(RESULTS / "221_dgws_revision_audit.csv", index=False)
    raw = pd.concat(raws, ignore_index=True)
    for c in raw.columns[raw.dtypes == object]:
        raw[c] = raw[c].astype("string")
    raw.to_parquet(EXTERNAL / "dgws_revision_audit_raw.parquet", index=False)
    print("days", len(rep), "rows compared", int(rep["rows_compared"].sum()), "stored != as-of latest", int(rep["rows_stored_ne_asof_latest"].fillna(0).sum()),
          "stored == post-cutoff issue", int(rep["rows_stored_equal_post_cutoff_issue"].fillna(0).sum()),
          "days with DA issue after cutoff", int((rep["da_issues_after_cutoff"].fillna(0) > 0).sum()),
          "first != latest rows", int(rep["rows_first_ne_latest"].fillna(0).sum()))


if __name__ == "__main__":
    main()
