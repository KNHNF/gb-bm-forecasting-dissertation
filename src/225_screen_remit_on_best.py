"""SCREENING ONLY (not headline): point-in-time REMIT features (src/172-174 outputs, read-only) on top of the best set.

Input (read-only): data/processed/remit_intraday_2021_2024_spike_features.parquet (per SP, 2021-2024). Each row was built
with publishTime <= cutoff_utc = SP start - 2 h, the latest revision per mrid among notices published by then, and Active events
overlapping that SP (src/172 active_overlap). That is a point-in-time rule, so it is admissible for D0 if we use only rows whose
cutoff_utc is strictly before the D0 cut-off (00:00 London of D). For each D we take the latest such row (the REMIT state
about 30 min before the cut-off) plus the change against the row 24 h earlier.
NOT used: data/processed/remit_daily_unavailable_capacity.csv (src/116). Its docstring says it uses each event's FINAL
revision (not point-in-time), so it is not as-of safe.
Features (3): remit_unavail_mw_at_cutoff, remit_active_assets_at_cutoff, remit_unavail_change_24h_mw.
Best set = base + 207 + 209 + 217 (217 passed the 221 revision audit). Variants: best, best+REMIT.
Also re-runs best_207_209 for reference. Eval 2022-01-01..2024-12-31 (REMIT coverage), dev only, holdout never read.
Ridge + HGB, DM (NW lag 7), Holm over the tests per target x model. cutoff_rule = headline_london_D0.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location("s214", ROOT / "src" / "214_screen_sources_long_window_ridge_compact.py")
s214 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s214)
PROC, RESULTS, CKPT = s214.PROC, s214.RESULTS, s214.PROC / "225_ckpt"
EVAL_START, EVAL_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31")
REMIT_IN = PROC / "remit_intraday_2021_2024_spike_features.parquet"
F217 = ["da_solar_mean_mw", "da_solar_peak_mw", "da_wind_dgws_mean_mw"]
FREMIT = ["remit_unavail_mw_at_cutoff", "remit_active_assets_at_cutoff", "remit_unavail_change_24h_mw"]


def remit_daily(sp: pd.DataFrame, dates) -> pd.DataFrame:
    f = sp.copy()
    f["cutoff_row_utc"] = pd.to_datetime(f["cutoff_utc"], utc=True)
    f = f.sort_values("cutoff_row_utc").reset_index(drop=True)
    times = f["cutoff_row_utc"].to_numpy()
    dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates)).dt.normalize().unique())
    cut = pd.DatetimeIndex(dates.tz_localize("Europe/London").tz_convert("UTC"))
    idx = np.searchsorted(times, cut.to_numpy(), side="left") - 1  # strictly before the cut-off
    prev = np.searchsorted(times, (cut - pd.Timedelta(hours=24)).to_numpy(), side="left") - 1
    out = pd.DataFrame({"date": dates, "cutoff_utc": cut})
    ok = (idx >= 0) & (prev >= 0)
    row = f.iloc[np.where(ok, idx, 0)].reset_index(drop=True)
    rowp = f.iloc[np.where(ok, prev, 0)].reset_index(drop=True)
    out["source_available_at_utc"] = row["cutoff_row_utc"].to_numpy()
    out["remit_unavail_mw_at_cutoff"] = row["unavailable_mw_capped"].to_numpy()
    out["remit_active_assets_at_cutoff"] = row["active_asset_count"].to_numpy()
    out["remit_unavail_change_24h_mw"] = row["unavailable_mw_capped"].to_numpy() - rowp["unavailable_mw_capped"].to_numpy()
    stale = (cut - out["source_available_at_utc"]) > pd.Timedelta(hours=2)  # outside coverage
    out.loc[~ok | stale.to_numpy(), FREMIT] = np.nan
    assert (out.dropna(subset=FREMIT)["source_available_at_utc"] < out.dropna(subset=FREMIT)["cutoff_utc"]).all()
    return out


def main() -> None:
    s214.EVAL_START = EVAL_START
    df = s214.load()
    df = df.merge(s214.external("elexon_solar_wind_forecast", F217), on="date", how="left")
    df = df.merge(remit_daily(pd.read_parquet(REMIT_IN), df["date"])[["date"] + FREMIT], on="date", how="left")
    dev, holdout_start = s214.split(df)
    dev = dev.loc[dev["date"] <= EVAL_END].reset_index(drop=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    metrics, dms = [], []
    for tname, (target, stem) in s214.TARGETS.items():
        b = s214.base_cols(stem) + s214.SRC["207"][1] + s214.SRC["209"][1]
        variants = {"best_207_209": b, "best_207_209_217": b + F217, "+REMIT": b + F217 + FREMIT}
        ev = dev.loc[dev["date"] >= EVAL_START]
        for kind in ["ridge", "hgb"]:
            preds = pd.DataFrame({"date": ev["date"], "actual": ev[target]})
            for vname, cols in variants.items():
                ck = CKPT / f"{tname}_{kind}_{vname.replace('+', 'p')}.parquet"
                if ck.exists():
                    p = pd.read_parquet(ck)["pred"]; p.index = ev.index
                else:
                    p = s214.rolling(dev, target, cols, kind)
                    pd.DataFrame({"pred": p.to_numpy()}).to_parquet(ck)
                preds[vname] = p
                print(tname, kind, vname, "done", flush=True)
            preds = preds.dropna()
            assert preds["date"].max() < holdout_start
            preds.assign(target=tname, model=kind, cutoff_rule=s214.CUTOFF_RULE, label=s214.LABEL).to_parquet(PROC / f"225_screening_predictions_{tname}_{kind}.parquet", index=False)
            for n in variants:
                e = preds["actual"] - preds[n]
                metrics.append({"target": tname, "model": kind, "variant": n, "mae_gbp": e.abs().mean(), "rmse_gbp": math.sqrt((e ** 2).mean()), "n_days": len(e)})
            rows = []
            for ref, n in [("best_207_209", "best_207_209_217"), ("best_207_209_217", "+REMIT")]:
                stat, p = s214.dm_test((preds["actual"] - preds[ref]).to_numpy(), (preds["actual"] - preds[n]).to_numpy())
                rows.append({"target": tname, "model": kind, "variant": n, "reference": ref, "dm_stat": stat, "p_value": p})
            for r, a in zip(rows, s214.holm([r["p_value"] for r in rows])):
                r["p_holm"] = a
            dms += rows
    meta = {"holdout_start": str(holdout_start.date()), "eval_start": str(EVAL_START.date()), "eval_end": str(EVAL_END.date()),
            "remit_coverage_days": int(df[FREMIT[0]].notna().sum()), "cutoff_rule": s214.CUTOFF_RULE, "label": s214.LABEL}
    m = pd.DataFrame(metrics).assign(**meta)
    d = pd.DataFrame(dms).assign(**meta)
    m.to_csv(RESULTS / "225_screening_metrics.csv", index=False)
    d.to_csv(RESULTS / "225_screening_dm.csv", index=False)
    print(meta)
    print(m[["target", "model", "variant", "mae_gbp", "rmse_gbp", "n_days"]].round(0).to_string(index=False))
    print(d[["target", "model", "variant", "reference", "dm_stat", "p_value", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
