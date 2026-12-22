"""Build the secondary half-hourly target "Elexon-derived indicative BM cost" (NOT the NESO balancing cost).

y[S, sp] = sum of EBOCF offer totalCashflow + EBOCF bid totalCashflow + DISBSAD cost for settlement date S and period sp,
excluding DISBSAD actions priced at >= 9,999 GBP/MWh (the 99,999 GBP/MWh placeholders; the same rule as src/207).
Sources (Elexon Insights API):
- https://data.elexon.co.uk/bmrs/api/v1/balancing/settlement/indicative/cashflows/all/{offer|bid}/{date}
- https://data.elexon.co.uk/bmrs/api/v1/datasets/DISBSAD?from=..&to=..
Vintage: the indicative cashflows are recomputed on S+1 (last observed run about 23:15 UTC). The target uses only EBOCF rows whose
createdDateTime <= the D-3 rule time (the last second of London day S+2), i.e. the S+1 vintage that is safely available at the
D-3 cut-off. SPs containing an EBOCF row created after that time are quarantined (target NaN, flag kept), because the earlier
vintage is not retrievable. DISBSAD has no creation time (same caveat as 207).
Later reconciliation-run (RF) values: the open API exposes no per-SP RF series for these cashflows, so the column
`rf_reconciliation_gbp` is kept as NaN and documented. RF values must never be used as the target.
Clock-change days: 46 SPs (spring) or 50 SPs (autumn). Every date gets a full grid of expected SPs with an `sp_valid` flag.
Outputs: data/processed/h48_sp_target.parquet (+ .meta.json), data/external/h48_sp_target_raw_checkpoint.parquet,
results/223_daily_reconciliation.csv. cutoff_rule = headline_london_D0 (target lag rule: usable as a lagged input only for D >= S+3).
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

import json as _json
from datetime import datetime as _dt

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
NAME = "h48_sp_target"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
START = "2018-04-01"
PLACEHOLDER_PRICE = 9_999.0
LAG_DAYS = 3
TARGET_NAME = "elexon_indicative_bm_cost_gbp"


def is_placeholder(cost, vol) -> bool:
    cost, vol = cost or 0.0, vol or 0.0
    return vol != 0 and abs(cost / vol) >= PLACEHOLDER_PRICE


def expected_sp(day) -> int:
    d = pd.Timestamp(day).normalize()
    start = d.tz_localize(LONDON)
    end = (d + pd.Timedelta(days=1)).tz_localize(LONDON)
    return int((end - start).total_seconds() // 1800)


def fetch_one(day: pd.Timestamp) -> pd.DataFrame:
    ds = day.strftime("%Y-%m-%d")
    parts = []
    for side in ("offer", "bid"):
        data = json.loads(http_get(f"{BASE}/balancing/settlement/indicative/cashflows/all/{side}/{ds}?format=json"))["data"]
        if data:
            f = pd.DataFrame(data)
            keep = [c for c in ["settlementDate", "settlementPeriod", "totalCashflow", "createdDateTime", "bmUnit"] if c in f]
            parts.append(f[keep].assign(kind=f"ebocf_{side}"))
    nxt = (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    prv = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows = json.loads(http_get(f"{BASE}/datasets/DISBSAD?" + urllib.parse.urlencode({"from": f"{ds}T00:00Z", "to": f"{nxt}T00:00Z", "format": "json"})))["data"]
    rows += json.loads(http_get(f"{BASE}/datasets/DISBSAD?" + urllib.parse.urlencode({"from": f"{prv}T22:00Z", "to": f"{ds}T00:00Z", "format": "json"})))["data"]
    rows = [r for r in rows if r.get("settlementDate") == ds]
    uniq = {(r["settlementPeriod"], r["id"]): r for r in rows}
    if uniq:
        d = pd.DataFrame([{"settlementDate": ds, "settlementPeriod": r["settlementPeriod"], "totalCashflow": r.get("cost") or 0.0,
                           "volume": r.get("volume") or 0.0, "placeholder": is_placeholder(r.get("cost"), r.get("volume"))} for r in uniq.values()])
        parts.append(d.assign(kind="disbsad"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"settlementDate": [ds]})


def build(raw: pd.DataFrame) -> pd.DataFrame:
    f = raw.dropna(subset=["settlementPeriod"]).copy()
    f["date"] = pd.to_datetime(f["settlementDate"].astype(str).str[:10]).dt.normalize()
    f["settlementPeriod"] = f["settlementPeriod"].astype(int)
    f["totalCashflow"] = pd.to_numeric(f["totalCashflow"], errors="coerce").fillna(0.0)
    if "placeholder" not in f:
        f["placeholder"] = False
    f["placeholder"] = f["placeholder"].fillna(False).astype(bool)
    rule = end_of_london_day_utc(f["date"] + pd.Timedelta(days=LAG_DAYS - 1)).to_numpy()
    created = pd.to_datetime(f.get("createdDateTime"), utc=True, errors="coerce") if "createdDateTime" in f else pd.Series(pd.NaT, index=f.index)
    f["created_after_rule"] = (f["kind"].str.startswith("ebocf")) & (created.to_numpy() > rule)
    ok = ~f["placeholder"]
    g = f.groupby(["date", "settlementPeriod"])
    sp = pd.DataFrame({
        "ebocf_offer_gbp": f.loc[f["kind"] == "ebocf_offer"].groupby(["date", "settlementPeriod"])["totalCashflow"].sum(),
        "ebocf_bid_gbp": f.loc[f["kind"] == "ebocf_bid"].groupby(["date", "settlementPeriod"])["totalCashflow"].sum(),
        "disbsad_cost_gbp": f.loc[(f["kind"] == "disbsad") & ok].groupby(["date", "settlementPeriod"])["totalCashflow"].sum(),
        "disbsad_placeholder_cost_gbp": f.loc[(f["kind"] == "disbsad") & ~ok].groupby(["date", "settlementPeriod"])["totalCashflow"].sum(),
        "n_created_after_rule": g["created_after_rule"].sum(),
        "max_created_utc": created.groupby([f["date"], f["settlementPeriod"]]).max(),
    })
    grid = pd.MultiIndex.from_tuples([(d, s) for d in sorted(f["date"].unique()) for s in range(1, 51)], names=["date", "settlementPeriod"])
    out = sp.reindex(grid).reset_index()
    out["expected_sp"] = out["date"].map(lambda d: expected_sp(d))
    out["sp_valid"] = out["settlementPeriod"] <= out["expected_sp"]
    for c in ["ebocf_offer_gbp", "ebocf_bid_gbp", "disbsad_cost_gbp", "disbsad_placeholder_cost_gbp", "n_created_after_rule"]:
        out.loc[out["sp_valid"], c] = out.loc[out["sp_valid"], c].fillna(0.0)
    out[TARGET_NAME] = out["ebocf_offer_gbp"] + out["ebocf_bid_gbp"] + out["disbsad_cost_gbp"]
    out["quarantined_late_vintage"] = out["n_created_after_rule"].fillna(0) > 0
    out.loc[out["quarantined_late_vintage"] | ~out["sp_valid"], TARGET_NAME] = np.nan
    out["rf_reconciliation_gbp"] = np.nan  # no open per-SP RF series; retrospective only, never the target
    out["usable_as_lagged_input_from_delivery_date"] = out["date"] + pd.Timedelta(days=LAG_DAYS)
    out["available_at_utc"] = end_of_london_day_utc(out["date"] + pd.Timedelta(days=LAG_DAYS - 1)).to_numpy()
    out["lag_input_cutoff_utc"] = delivery_cutoff_utc(out["usable_as_lagged_input_from_delivery_date"]).to_numpy()
    out["target_label"] = "Elexon-derived indicative BM cost (not NESO balancing cost)"
    out["cutoff_rule"] = CUTOFF_RULE
    return out


def reconcile(sp: pd.DataFrame, raw207: pd.DataFrame) -> pd.DataFrame:
    v = sp.loc[sp["sp_valid"]]
    day = v.groupby("date").agg(sp_sum_gbp=("ebocf_offer_gbp", "sum"), bid=("ebocf_bid_gbp", "sum"), dis=("disbsad_cost_gbp", "sum"))
    day["sp_sum_gbp"] = day["sp_sum_gbp"] + day["bid"] + day["dis"]
    r = raw207.copy()
    r["date"] = pd.to_datetime(r["settlement_date"]).dt.normalize()
    r["daily_207_gbp"] = r["ebocf_offer_gbp"] + r["ebocf_bid_gbp"] + r["disbsad_cost_gbp"]
    both = day[["sp_sum_gbp"]].join(r.set_index("date")["daily_207_gbp"], how="inner")
    both["abs_diff_gbp"] = (both["sp_sum_gbp"] - both["daily_207_gbp"]).abs()
    return both.reset_index()


def main() -> None:
    end = pd.Timestamp.now(tz=LONDON).tz_localize(None).normalize() - pd.Timedelta(days=1)
    days = list(pd.date_range(START, end))
    raw = fetch_days_checkpointed(fetch_one, days, NAME, every=50)
    sp = build(raw)
    asof_bad = int((sp["available_at_utc"] >= sp["lag_input_cutoff_utc"]).sum())
    assert asof_bad == 0, "lag rule breaks the D0 cut-off"
    PROC.mkdir(exist_ok=True)
    sp.to_parquet(PROC / f"{NAME}.parquet", index=False)
    rec = reconcile(sp, pd.read_parquet(EXTERNAL / "elexon_bm_cost_raw.parquet"))
    RESULTS.mkdir(exist_ok=True)
    rec.to_csv(RESULTS / "223_daily_reconciliation.csv", index=False)
    v = sp.loc[sp["sp_valid"]]
    meta = {"rows": len(sp), "valid_sp_rows": int(len(v)), "days": int(sp["date"].nunique()),
            "date_min": str(sp["date"].min().date()), "date_max": str(sp["date"].max().date()),
            "sp_quarantined_late_vintage": int(v["quarantined_late_vintage"].sum()),
            "placeholder_cost_excluded_gbp": float(v["disbsad_placeholder_cost_gbp"].sum()),
            "reconciliation_days": int(len(rec)), "reconciliation_days_abs_diff_gt_1gbp": int((rec["abs_diff_gbp"] > 1).sum()),
            "reconciliation_max_abs_diff_gbp": float(rec["abs_diff_gbp"].max()) if len(rec) else None,
            "days_46_sp": int((sp.groupby("date")["expected_sp"].first() == 46).sum()), "days_50_sp": int((sp.groupby("date")["expected_sp"].first() == 50).sum()),
            "target_label": "Elexon-derived indicative BM cost (not NESO balancing cost)", "cutoff_rule": CUTOFF_RULE,
            "built_at": _dt.now().astimezone().isoformat(timespec="seconds"), "script": Path(__file__).name}
    (PROC / f"{NAME}.meta.json").write_text(_json.dumps(meta, indent=2))
    print(meta, flush=True)


if __name__ == "__main__":
    main()
