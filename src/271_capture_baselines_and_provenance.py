"""Capture live baseline inputs and save every baseline forecast before the London D0 cut-off, with provenance.

For delivery day D (run after the snapshot exists and before D0): fetches the Elexon EBOCF+DISBSAD proxy for settlement day D-3 and the
NESO daily-cost feed as it stands now, saves both with SHA-256, computes B1 (weekday-month mean), B2 (mean of the 7 most recent complete
days present in the NESO feed), B3 (wind and demand Ridge), B4 (OLS on the D-3 proxy), B4c (plus weekday terms) and B6 (mean of B1 and B4),
and writes results/271_prospective_baselines_D.json once. An arm whose input is missing is replaced by B1 and flagged as fallback.
Provenance (git commit, working-tree state, pip freeze hash, Python version, hash of the candidate forecast file) is recorded.
Refuses to run at or after the cut-off. B5 is not captured here: it comes from CKAN upload timestamps (src/204).
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"; EXT = ROOT / "data" / "external"; RESULTS = ROOT / "results"
RAW = ROOT / "data" / "raw" / "prospective_clean_source_payloads"; SNAP = ROOT / "data" / "raw" / "prospective_clean_snapshots"
TARGET = "neso_daily_cost_gbp"; EMBARGO = 15
PHYS = ["wind_da_earliest_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]
ARMS = ["B1", "B2", "B3", "B4", "B4c", "B6"]


def sha_bytes(b): return hashlib.sha256(b).hexdigest()


def load_module(file, name):
    s = importlib.util.spec_from_file_location(name, ROOT / "src" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def cutoff(day): return pd.Timestamp(day).tz_localize("Europe/London").tz_convert("UTC")


def write_new(path, body):
    with open(path, "xb") as fh:
        fh.write(body)


def fetch_proxy(day):
    """Elexon EBOCF+DISBSAD summary for settlement day `day` (src/207)."""
    m = load_module("207_fetch_elexon_bm_cost.py", "elx207")
    return m.fetch_day(pd.Timestamp(day))


def fetch_neso():
    """Current NESO daily balancing cost feed at settlement-period level (src/06)."""
    return load_module("06_reconcile_target.py", "rec06").load_neso()


def provenance(forecast_path):
    def run(*a):
        try:
            return subprocess.run(a, cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:  # provenance must never block the forecast
            return f"unavailable: {e}"
    freeze = run(sys.executable, "-m", "pip", "freeze")
    return {"git_commit": run("git", "rev-parse", "HEAD"), "git_dirty_files": len(run("git", "status", "--porcelain").splitlines()),
            "pip_freeze_sha256": sha_bytes(freeze.encode()), "python": sys.version.split()[0],
            "script_sha256": {f.name: sha_bytes(f.read_bytes().replace(b"\r\n", b"\n")) for f in sorted((ROOT / "src").glob("2[45][0-9]_*.py")) + sorted((ROOT / "src").glob("271_*.py"))},
            "candidate_forecast_sha256": sha_bytes(forecast_path.read_bytes()) if forecast_path.exists() else None}


def baselines(day, history, neso_periods, proxy_pairs, proxy_live, snapshot):
    d = pd.Timestamp(day).normalize(); errors = {}; out = {}
    h = history.copy(); h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    train = h[h.date <= d - pd.Timedelta(days=EMBARGO)].dropna(subset=[TARGET])
    means = train.groupby(["day_of_week", train.date.dt.month])[TARGET].mean(); fb = float(train[TARGET].mean())
    out["B1"] = float(means.get((int(d.dayofweek), int(d.month)), fb))
    try:
        t3 = train.dropna(subset=PHYS)
        m3 = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 4, 25)))]).fit(t3[PHYS], t3[TARGET])
        out["B3"] = float(m3.predict(pd.DataFrame([{k: snapshot[k] for k in PHYS}]))[0])
    except Exception as e:
        errors["B3"] = repr(e)
    try:
        p = neso_periods.copy(); p["day"] = pd.to_datetime(p["SETT_DATE"]).dt.normalize()
        daily = p.groupby("day").agg(total=("neso_total", "sum"), n=("SETT_PERIOD", "count"))
        complete = daily[daily.n.isin([46, 48, 50])].sort_index().tail(7)
        if len(complete) < 7:
            raise ValueError("fewer than 7 complete NESO days in the feed")
        out["B2"] = float(complete.total.mean()); out["b2_dates"] = [str(x.date()) for x in complete.index]
    except Exception as e:
        errors["B2"] = repr(e)
    try:
        pr = proxy_pairs[proxy_pairs.date <= d - pd.Timedelta(days=EMBARGO)].dropna()
        if len(pr) < 100 or proxy_live is None:
            raise ValueError("no live proxy or too few training pairs")
        m4 = LinearRegression().fit(pr[["proxy_d3"]], pr[TARGET]); out["B4"] = float(m4.predict(pd.DataFrame({"proxy_d3": [proxy_live]}))[0])
        def design(x, wd):
            cols = {f"wd_{i}": (wd == i).astype(float) for i in range(7)}
            return pd.concat([x[["proxy_d3"]].reset_index(drop=True), pd.DataFrame(cols).reset_index(drop=True)], axis=1)
        m4c = LinearRegression().fit(design(pr, pr.date.dt.dayofweek.to_numpy()), pr[TARGET])
        out["B4c"] = float(m4c.predict(design(pd.DataFrame({"proxy_d3": [proxy_live]}), np.array([d.dayofweek])))[0])
        out["B6"] = 0.5 * (out["B1"] + out["B4"])
    except Exception as e:
        errors["B4"] = repr(e)
    scored = {}
    for arm in ARMS:
        if arm in out:
            scored[arm] = {"value": out[arm], "fallback": False}
        else:
            scored[arm] = {"value": out["B1"], "fallback": True}
    return scored, out, errors


def main(day, now=None):
    d = pd.Timestamp(day).normalize(); c = cutoff(d)
    now = pd.Timestamp(now).tz_convert("UTC") if now is not None else pd.Timestamp.now(tz="UTC")
    if now >= c:
        raise ValueError("Baseline capture must be before London D0")
    folder = RAW / str(d.date()) / "baseline_inputs"; folder.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"271_prospective_baselines_{d.date()}.json"
    if out_path.exists():
        raise FileExistsError("Refusing to overwrite baselines")
    snapshot = json.loads((SNAP / str(d.date()) / "snapshot.json").read_text(encoding="utf-8"))
    evidence = {}
    try:
        rec = fetch_proxy(d - pd.Timedelta(days=3)); body = json.dumps(rec, default=str, sort_keys=True).encode()
        write_new(folder / "elexon_proxy_d3.json", body); evidence["elexon_proxy_d3"] = {"file": "elexon_proxy_d3.json", "sha256": sha_bytes(body), "settlement_date": rec["settlement_date"],
            "ebocf_max_created_utc": rec.get("ebocf_max_created_utc")}
        complete = min(rec["ebocf_offer_sp"], rec["ebocf_bid_sp"]) >= 46
        proxy_live = rec["ebocf_offer_gbp"] + rec["ebocf_bid_gbp"] + rec["disbsad_cost_gbp"] if complete else None
    except Exception as e:
        evidence["elexon_proxy_d3"] = {"error": repr(e)}; proxy_live = None
    try:
        neso = fetch_neso(); body = neso.to_csv(index=False).encode()
        write_new(folder / "neso_daily_cost_feed.csv", body); evidence["neso_feed"] = {"file": "neso_daily_cost_feed.csv", "sha256": sha_bytes(body), "rows": len(neso), "latest_sett_date": str(pd.to_datetime(neso.SETT_DATE).max().date())}
    except Exception as e:
        evidence["neso_feed"] = {"error": repr(e)}; neso = pd.DataFrame({"SETT_DATE": [], "SETT_PERIOD": [], "neso_total": []})
    history = pd.read_parquet(PROC / "clean_daily_development_features.parquet")
    pairs = pd.read_parquet(EXT / "elexon_bm_cost.parquet")[["delivery_date", "d3_elexon_bm_cost_gbp"]].rename(columns={"delivery_date": "date", "d3_elexon_bm_cost_gbp": "proxy_d3"})
    pairs["date"] = pd.to_datetime(pairs["date"]).dt.normalize()
    h = history.copy(); h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    pairs = pairs.merge(h[["date", TARGET]], on="date", how="inner")
    scored, raw_values, errors = baselines(d, history, neso, pairs, proxy_live, snapshot)
    created = datetime.now(UTC)
    if pd.Timestamp(created) >= c:
        raise ValueError("Baselines finished at or after the cut-off; not saved")
    result = {"delivery_date": str(d.date()), "cutoff_utc": c.isoformat(), "created_at_utc": created.isoformat(), "arms": scored, "b2_dates_used": raw_values.get("b2_dates"),
              "errors": errors, "inputs": evidence, "provenance": provenance(RESULTS / f"244_prospective_clean_forecast_{d.date()}.json"),
              "scope": "baselines saved before delivery; fallback arms use B1"}
    write_new(out_path, json.dumps(result, indent=2).encode()); print(out_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--delivery-date", required=True); main(p.parse_args().delivery_date)
