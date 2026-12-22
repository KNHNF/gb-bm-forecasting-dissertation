"""SCREENING ONLY (not headline): long-window, development-only re-screen of sources 207-210.

Uses F1x (src/213). Holdout = last HOLDOUT_DAYS (365) rows with is_feature_complete_x; it is never read.
Targets: NESO daily cost (total) and its constraint component (neso_constraints_gbp).
Models: HistGradientBoosting (seed 42) and Ridge (median impute + standardise + RidgeCV alpha grid,
all fitted inside each training window only).
Compact feature sets (pre-selected before seeing results, 3 per source):
  base: target lag14, lag21, lag14-20 mean, wind_da_earliest_mw, dow/month sin-cos
  207: d3_elexon_bm_cost_gbp, d3_elexon_bm_cost_7d_sum, d3_disbsad_cost_gbp
  208: lag14_cost_thermal, lag14_cost_constraint_total_7d, lag14_share_thermal
  209: d3_ssp_mean, d3_sbp_max, d3_niv_abs_mean_mwh
  210: wind_da_error_d1_mw, d1_fuel_mw_CCGT, d1_fuel_wind_share
Variants: base, each source alone (+207, +208, +209, +210), cumulative (+207+208, ..., all).
Rolling origin: all development days from EVAL_START, 30-day blocks, expanding window.
DM on squared error with Newey-West (lag 7); Holm across all variant-vs-base tests within each
target x model family. Checkpoints per (target, model, variant) in data/processed/214_ckpt/.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
RESULTS = ROOT / "results"
CKPT = PROC / "214_ckpt"
HOLDOUT_DAYS = 365
EVAL_START = pd.Timestamp("2021-01-01")
REFIT_DAYS = 30
MIN_TRAIN = 730
NW_LAG = 7
CUTOFF_RULE = "headline_london_D0"
LABEL = "screening_development_only_not_headline"
TARGETS = {"total": ("neso_daily_cost_gbp", "cost"), "constraints": ("neso_constraints_gbp", "constraints")}
CAL = ["wind_da_earliest_mw", "dow_sin", "dow_cos", "month_sin", "month_cos"]
SRC = {"207": ("elexon_bm_cost", ["d3_elexon_bm_cost_gbp", "d3_elexon_bm_cost_7d_sum", "d3_disbsad_cost_gbp"]),
       "208": ("neso_constraint_breakdown", ["lag14_cost_thermal", "lag14_cost_constraint_total_7d", "lag14_share_thermal"]),
       "209": ("elexon_system_prices", ["d3_ssp_mean", "d3_sbp_max", "d3_niv_abs_mean_mwh"]),
       "210": ("elexon_fuel_and_wind", ["wind_da_error_d1_mw", "d1_fuel_mw_CCGT", "d1_fuel_wind_share"])}


def base_cols(stem: str) -> list[str]:
    return [f"{stem}_lag14_gbp", f"{stem}_lag21_gbp", f"{stem}_lag14_7d_mean_gbp"] + CAL


def variants(stem: str) -> dict:
    b = base_cols(stem)
    v = {"base": b}
    for s in SRC:
        v[f"+{s}"] = b + SRC[s][1]
    acc = list(b)
    keys = []
    for s in SRC:
        acc = acc + SRC[s][1]
        keys.append(s)
        if len(keys) > 1:
            v["+" + "+".join(keys)] = list(acc)
    return v


def external(name: str, cols: list[str]) -> pd.DataFrame:
    ext = pd.read_parquet(EXT / f"{name}.parquet")
    used = ext.dropna(subset=["source_available_at_utc"])
    assert (used["source_available_at_utc"] < used["cutoff_utc"]).all(), f"{name} breaks the as-of rule"
    assert (ext["cutoff_rule"] == CUTOFF_RULE).all()
    ext["date"] = pd.to_datetime(ext["delivery_date"]).dt.normalize()
    return ext[["date"] + cols].drop_duplicates("date")


def load() -> pd.DataFrame:
    df = pd.read_parquet(PROC / "f1x_daily_features.parquet")
    assert (df["cutoff_rule"] == CUTOFF_RULE).all()
    for name, cols in SRC.values():
        cols = [c for c in cols if c not in df.columns]
        df = df.merge(external(name, cols), on="date", how="left")
    return df


def split(df: pd.DataFrame):
    usable = df.loc[df["is_feature_complete_x"]].sort_values("date").reset_index(drop=True)
    holdout_start = usable.iloc[-HOLDOUT_DAYS]["date"]
    dev = usable.loc[usable["date"] < holdout_start].reset_index(drop=True)
    assert dev["date"].max() < holdout_start
    return dev, holdout_start


def make_model(kind: str):
    if kind == "hgb":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def rolling(dev: pd.DataFrame, target: str, cols: list[str], kind: str) -> pd.Series:
    ev = dev.loc[dev["date"] >= EVAL_START]
    preds = pd.Series(np.nan, index=ev.index)
    for start in range(0, len(ev), REFIT_DAYS):
        block = ev.iloc[start:start + REFIT_DAYS]
        train = dev.loc[(dev["date"] < block["date"].min()) & dev[target].notna()]
        if len(train) < MIN_TRAIN:
            continue
        m = make_model(kind).fit(train[cols].to_numpy(float), train[target].to_numpy(float))
        preds.loc[block.index] = m.predict(block[cols].to_numpy(float))
    return preds


def dm_test(e_a, e_b, lag: int = NW_LAG):
    d = e_a ** 2 - e_b ** 2
    n = len(d)
    dc = d - d.mean()
    var = (dc @ dc) / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / math.sqrt(var / n) if var > 0 else 0.0
    return stat, math.erfc(abs(stat) / math.sqrt(2))


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def main(smoke: bool = False) -> None:
    df = load()
    dev, holdout_start = split(df)
    CKPT.mkdir(parents=True, exist_ok=True)
    metrics, dms = [], []
    for tname, (target, stem) in TARGETS.items():
        ev = dev.loc[dev["date"] >= EVAL_START, ["date", target, f"{stem}_lag14_gbp"]].copy()
        for kind in ["ridge", "hgb"]:
            preds = pd.DataFrame({"date": ev["date"], "actual": ev[target], "naive_lag14": ev[f"{stem}_lag14_gbp"]})
            for vname, cols in variants(stem).items():
                ck = CKPT / f"{tname}_{kind}_{vname.replace('+', 'p')}.parquet"
                if ck.exists():
                    p = pd.read_parquet(ck)["pred"]
                    p.index = ev.index
                else:
                    p = rolling(dev, target, cols, kind)
                    pd.DataFrame({"pred": p.to_numpy()}).to_parquet(ck)
                preds[vname] = p
                print(tname, kind, vname, "done", flush=True)
            preds = preds.dropna()
            assert preds["date"].max() < holdout_start
            preds.assign(target=tname, model=kind, cutoff_rule=CUTOFF_RULE, label=LABEL).to_parquet(PROC / f"214_screening_predictions_{tname}_{kind}.parquet", index=False)
            names = [c for c in preds.columns if c not in ("date", "actual")]
            for n in names:
                e = preds["actual"] - preds[n]
                metrics.append({"target": tname, "model": kind, "variant": n, "mae_gbp": e.abs().mean(), "rmse_gbp": math.sqrt((e ** 2).mean()), "n_days": len(e)})
            rows = []
            eb = (preds["actual"] - preds["base"]).to_numpy()
            for n in names:
                if n in ("base", "naive_lag14"):
                    continue
                stat, p = dm_test(eb, (preds["actual"] - preds[n]).to_numpy())
                rows.append({"target": tname, "model": kind, "variant": n, "reference": "base", "dm_stat": stat, "p_value": p})
            adj = holm([r["p_value"] for r in rows])
            for r, a in zip(rows, adj):
                r["p_holm"] = a
            dms += rows
    meta = {"holdout_start": str(holdout_start.date()), "eval_start": str(EVAL_START.date()), "dev_end": str(dev["date"].max().date()), "cutoff_rule": CUTOFF_RULE, "label": LABEL}
    m = pd.DataFrame(metrics).assign(**meta)
    d = pd.DataFrame(dms).assign(**meta)
    base = m.loc[m["variant"] == "base"].set_index(["target", "model"])["mae_gbp"]
    m["mae_vs_base_pct"] = 100 * (m["mae_gbp"] / m.set_index(["target", "model"]).index.map(base) - 1)
    RESULTS.mkdir(exist_ok=True)
    m.to_csv(RESULTS / "214_screening_metrics.csv", index=False)
    d.to_csv(RESULTS / "214_screening_dm.csv", index=False)
    print(meta)
    pd.set_option("display.width", 250)
    print(m[["target", "model", "variant", "mae_gbp", "rmse_gbp", "mae_vs_base_pct", "n_days"]].round(1).to_string(index=False))
    print(d[["target", "model", "variant", "dm_stat", "p_value", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
