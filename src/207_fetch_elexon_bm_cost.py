"""Build a fast official GB balancing-cost signal from Elexon settlement data: EBOCF + DISBSAD.

Sources (Elexon Insights API, BSC open data licence):
- Indicative period BMU cashflows (EBOCF), offers and bids, by settlement date:
  https://data.elexon.co.uk/bmrs/api/v1/balancing/settlement/indicative/cashflows/all/{offer|bid}/{date}
- Disaggregated BSAD (DISBSAD): NESO's non-BM balancing trades, cost per action:
  https://data.elexon.co.uk/bmrs/api/v1/datasets/DISBSAD?from=..&to=.. (max one day per call)
Daily cost = sum(offer totalCashflow) + sum(bid totalCashflow) + sum(DISBSAD cost), excluding DISBSAD
actions priced at >= 9,999 GBP/MWh. These are placeholder prices (99,999 GBP/MWh) on the 2022/23
coal-contingency units (RATS-1, WBUPS-1/2), which NESO's daily cost does not count at face value;
their sum is kept in `disbsad_placeholder_cost_gbp`. Spot checks
for 2026-09-28 to 2026-10-06 matched NESO Daily Balancing Costs within about 1-2%.
As-of rule: EBOCF records carry `createdDateTime`. Records first appear about 50 min after
each period starts, and are recomputed on S+1 (observed at ~12:45 UTC and again at ~23:15 UTC).
The 23:15 UTC rerun lands after a BST cut-off (23:00 UTC), so D-2 is NOT safe. DISBSAD has no
timestamp. Settlement date S is therefore used only for targets D >= S+3 (available from the
last second of London day S+2). Observed EBOCF creation times are kept in
`ebocf_max_created_utc`, with `created_after_rule` flagging days whose latest stored version is
later than the rule time, for example later revisions.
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

from concurrent.futures import ThreadPoolExecutor

NAME = "elexon_bm_cost"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
START = "2018-04-01"
WORKERS = 6
LAG_DAYS = 3  # D-2 would breach the BST cut-off: the last EBOCF rerun lands ~23:15 UTC on S+1


PLACEHOLDER_PRICE = 9_999.0  # GBP/MWh; e.g. 99,999 GBP/MWh coal-contingency (RATS/WBUPS) trades in winter 2022/23


def is_placeholder(row: dict) -> bool:
    """DISBSAD actions priced at the 99,999 GBP/MWh placeholder are not real balancing costs in the NESO total."""
    cost, vol = row.get("cost") or 0.0, row.get("volume") or 0.0
    return vol != 0 and abs(cost / vol) >= PLACEHOLDER_PRICE


def fetch_day(day: pd.Timestamp) -> dict:
    ds = day.strftime("%Y-%m-%d")
    rec = {"settlement_date": ds}
    created = []
    for side in ("offer", "bid"):
        data = json.loads(http_get(f"{BASE}/balancing/settlement/indicative/cashflows/all/{side}/{ds}?format=json"))["data"]
        rec[f"ebocf_{side}_gbp"] = float(sum((r.get("totalCashflow") or 0.0) for r in data))
        rec[f"ebocf_{side}_rows"] = len(data)
        rec[f"ebocf_{side}_sp"] = len({r["settlementPeriod"] for r in data})
        created += [r["createdDateTime"] for r in data if r.get("createdDateTime")]
    nxt = (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    q = urllib.parse.urlencode({"from": f"{ds}T00:00Z", "to": f"{nxt}T00:00Z", "format": "json"})
    rows = [r for r in json.loads(http_get(f"{BASE}/datasets/DISBSAD?{q}"))["data"] if r.get("settlementDate") == ds]
    rows += [r for r in json.loads(http_get(f"{BASE}/datasets/DISBSAD?" + urllib.parse.urlencode(
        {"from": f"{(day - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}T22:00Z", "to": f"{ds}T00:00Z", "format": "json"})))["data"]
             if r.get("settlementDate") == ds]
    uniq = {(r["settlementPeriod"], r["id"]): r for r in rows}
    placeholder = [r for r in uniq.values() if is_placeholder(r)]
    rec["disbsad_cost_gbp"] = float(sum((r.get("cost") or 0.0) for r in uniq.values() if not is_placeholder(r)))
    rec["disbsad_placeholder_cost_gbp"] = float(sum((r.get("cost") or 0.0) for r in placeholder))
    rec["disbsad_placeholder_actions"] = len(placeholder)
    rec["disbsad_volume_mwh"] = float(sum((r.get("volume") or 0.0) for r in uniq.values()))
    rec["disbsad_actions"] = len(uniq)
    rec["ebocf_max_created_utc"] = max(created) if created else None
    rec["ebocf_min_created_utc"] = min(created) if created else None
    return rec


def fetch_range(start: str = START, end: str | None = None) -> pd.DataFrame:
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    days = list(pd.date_range(start, end_ts))
    recs = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, rec in enumerate(pool.map(fetch_day, days), 1):
            recs.append(rec)
            if i % 100 == 0:
                print(f"progress {i}/{len(days)} {rec['settlement_date']}", flush=True)
    return pd.DataFrame(recs)


def daily(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["settlement_date"]).dt.normalize()
    frame["elexon_bm_cost_gbp"] = frame["ebocf_offer_gbp"] + frame["ebocf_bid_gbp"] + frame["disbsad_cost_gbp"]
    frame["ebocf_max_created_utc"] = pd.to_datetime(frame["ebocf_max_created_utc"], utc=True)
    return frame.set_index("date").sort_index()


def asof_features(day: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    full = day.reindex(pd.date_range(day.index.min(), day.index.max()))
    cols = ["elexon_bm_cost_gbp", "ebocf_offer_gbp", "ebocf_bid_gbp", "disbsad_cost_gbp"]
    feats = full[cols].add_prefix(f"d{lag_days}_").copy()
    feats[f"d{lag_days}_elexon_bm_cost_7d_sum"] = full["elexon_bm_cost_gbp"].rolling(7, min_periods=7).sum()
    feats["source_complete_sp"] = full[["ebocf_offer_sp", "ebocf_bid_sp"]].min(axis=1)
    feats["source_date"] = full.index
    feats["delivery_date"] = full.index + pd.Timedelta(days=lag_days)
    feats["source_available_at_utc"] = end_of_london_day_utc(feats["delivery_date"] - pd.Timedelta(days=1)).set_axis(feats.index)
    feats["cutoff_utc"] = delivery_cutoff_utc(feats["delivery_date"]).set_axis(feats.index)
    rule_time = end_of_london_day_utc(feats["source_date"] + pd.Timedelta(days=lag_days - 1)).set_axis(feats.index)
    feats["ebocf_max_created_utc"] = full["ebocf_max_created_utc"]
    feats["created_after_rule"] = feats["ebocf_max_created_utc"] > rule_time
    feats.loc[full["elexon_bm_cost_gbp"].isna(), "source_available_at_utc"] = pd.NaT
    feats["source_id"] = NAME
    feats["cutoff_rule"] = CUTOFF_RULE
    return feats.reset_index(drop=True)


def reconcile(day: pd.DataFrame, target_path: Path) -> pd.DataFrame:
    target = pd.read_parquet(target_path, columns=["date", "neso_daily_cost_gbp"])
    target["date"] = pd.to_datetime(target["date"]).dt.normalize()
    both = day[["elexon_bm_cost_gbp"]].join(target.set_index("date"), how="inner").dropna()
    both["year"] = both.index.year
    rows = []
    for key, grp in list(both.groupby("year")) + [("ALL", both)]:
        rows.append({"period": key, "days": len(grp), "elexon_bn": grp["elexon_bm_cost_gbp"].sum() / 1e9,
                     "neso_bn": grp["neso_daily_cost_gbp"].sum() / 1e9,
                     "ratio": grp["elexon_bm_cost_gbp"].sum() / grp["neso_daily_cost_gbp"].sum(),
                     "pearson": grp["elexon_bm_cost_gbp"].corr(grp["neso_daily_cost_gbp"]),
                     "spearman": grp["elexon_bm_cost_gbp"].rank().corr(grp["neso_daily_cost_gbp"].rank()),
                     "median_abs_pct_err": float((grp["elexon_bm_cost_gbp"] / grp["neso_daily_cost_gbp"] - 1).abs().median())})
    return pd.DataFrame(rows)


def main() -> None:
    import os
    cache = EXTERNAL / f"{NAME}_raw_checkpoint.parquet"
    if cache.exists() and os.environ.get("ELEXON_BM_COST_REFETCH") != "1":
        raw = pd.read_parquet(cache)  # resume after a failure in the post-processing step
    else:
        raw = fetch_range(os.environ.get("ELEXON_BM_COST_START", START))
        EXTERNAL.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(cache, index=False)
    print(f"fetched {len(raw)} settlement days", flush=True)
    day = daily(raw)
    features = asof_features(day)
    assert_asof(features)
    extra = {"share_days_created_after_rule": round(float(features["created_after_rule"].mean()), 4)}
    target = ROOT / "data" / "processed" / "neso_daily_target.parquet"
    if target.exists():
        rec = reconcile(day, target)
        EXTERNAL.mkdir(parents=True, exist_ok=True)
        rec.to_csv(EXTERNAL / f"{NAME}_reconciliation.csv", index=False)
        extra["reconciliation_all"] = {k: round(float(v), 4) for k, v in rec.iloc[-1].drop("period").items()}
    meta = write_outputs(NAME, features, raw, [f"{BASE}/balancing/settlement/indicative/cashflows/all/{{offer,bid}}/{{date}}",
                                               f"{BASE}/datasets/DISBSAD?from=..&to=.."],
                         f"Settlement date S usable for targets D >= S+{LAG_DAYS} (last EBOCF rerun observed ~23:15 UTC on S+1; DISBSAD no timestamp)", extra)
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
