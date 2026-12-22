"""SCREENING ONLY (not headline): incremental value of sources 217-219 on top of the current best (base + 207 + 209).

Reuses the 214 framework (imported, not edited): F1x (src/213), holdout = last 365 complete days (never read),
rolling origin with 30-day refits and an expanding window, ridge + HGB, DM on squared error (NW lag 7), and
Holm across the comparisons vs "best" within each target x model. Targets: total NESO cost and its constraint component.
EVAL_START = 2022-01-01, because the NDF demand forecast (218) only exists on the API from about late 2021.
Compact sets (3 each, chosen before seeing results):
  217 DGWS: da_solar_mean_mw, da_solar_peak_mw, da_wind_dgws_mean_mw
  218 NDF:  ndf_mean_mw, ndf_peak_mw, ndf_peak_minus_min_mw
  219 IC:   d1_ic_net_import_mean_mw, d1_ic_net_import_min_mw, d1_ic_export_sp_share
cutoff_rule = headline_london_D0. Checkpoints in data/processed/220_ckpt/.
"""

import importlib.util
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location("s214", ROOT / "src" / "214_screen_sources_long_window_ridge_compact.py")
s214 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s214)

PROC, RESULTS, CKPT = s214.PROC, s214.RESULTS, s214.PROC / "220_ckpt"
EVAL_START = pd.Timestamp("2022-01-01")
NEW = {"217": ("elexon_solar_wind_forecast", ["da_solar_mean_mw", "da_solar_peak_mw", "da_wind_dgws_mean_mw"]),
       "218": ("elexon_demand_forecast", ["ndf_mean_mw", "ndf_peak_mw", "ndf_peak_minus_min_mw"]),
       "219": ("interconnector_flows", ["d1_ic_net_import_mean_mw", "d1_ic_net_import_min_mw", "d1_ic_export_sp_share"])}


def variants(stem: str, available: list[str]) -> dict:
    best = s214.base_cols(stem) + s214.SRC["207"][1] + s214.SRC["209"][1]
    v = {"best_207_209": best}
    for k in available:
        v[f"+{k}"] = best + NEW[k][1]
    if len(available) > 1:
        v["+" + "+".join(available)] = best + sum((NEW[k][1] for k in available), [])
    return v


def main() -> None:
    s214.EVAL_START = EVAL_START
    df = s214.load()
    available = [k for k, (name, _) in NEW.items() if (s214.EXT / f"{name}.parquet").exists()]
    for k in available:
        df = df.merge(s214.external(NEW[k][0], NEW[k][1]), on="date", how="left")
    dev, holdout_start = s214.split(df)
    CKPT.mkdir(parents=True, exist_ok=True)
    metrics, dms = [], []
    for tname, (target, stem) in s214.TARGETS.items():
        ev = dev.loc[dev["date"] >= EVAL_START]
        for kind in ["ridge", "hgb"]:
            preds = pd.DataFrame({"date": ev["date"], "actual": ev[target]})
            for vname, cols in variants(stem, available).items():
                ck = CKPT / f"{tname}_{kind}_{vname.replace('+', 'p')}.parquet"
                if ck.exists():
                    p = pd.read_parquet(ck)["pred"]
                    p.index = ev.index
                else:
                    p = s214.rolling(dev, target, cols, kind)
                    pd.DataFrame({"pred": p.to_numpy()}).to_parquet(ck)
                preds[vname] = p
                print(tname, kind, vname, "done", flush=True)
            preds = preds.dropna()
            assert preds["date"].max() < holdout_start
            preds.assign(target=tname, model=kind, cutoff_rule=s214.CUTOFF_RULE, label=s214.LABEL).to_parquet(PROC / f"220_screening_predictions_{tname}_{kind}.parquet", index=False)
            names = [c for c in preds.columns if c not in ("date", "actual")]
            eb = (preds["actual"] - preds["best_207_209"]).to_numpy()
            for n in names:
                e = preds["actual"] - preds[n]
                metrics.append({"target": tname, "model": kind, "variant": n, "mae_gbp": e.abs().mean(), "rmse_gbp": math.sqrt((e ** 2).mean()), "n_days": len(e)})
            rows = []
            for n in names[1:]:
                stat, p = s214.dm_test(eb, (preds["actual"] - preds[n]).to_numpy())
                rows.append({"target": tname, "model": kind, "variant": n, "reference": "best_207_209", "dm_stat": stat, "p_value": p})
            for r, a in zip(rows, s214.holm([r["p_value"] for r in rows])):
                r["p_holm"] = a
            dms += rows
    meta = {"holdout_start": str(holdout_start.date()), "eval_start": str(EVAL_START.date()), "dev_end": str(dev["date"].max().date()),
            "sources_available": ",".join(available), "cutoff_rule": s214.CUTOFF_RULE, "label": s214.LABEL}
    m = pd.DataFrame(metrics).assign(**meta)
    base = m.loc[m["variant"] == "best_207_209"].set_index(["target", "model"])["mae_gbp"]
    m["mae_vs_best_pct"] = 100 * (m["mae_gbp"] / m.set_index(["target", "model"]).index.map(base) - 1)
    d = pd.DataFrame(dms).assign(**meta)
    m.to_csv(RESULTS / "220_screening_metrics.csv", index=False)
    d.to_csv(RESULTS / "220_screening_dm.csv", index=False)
    print(meta)
    print(m[["target", "model", "variant", "mae_gbp", "rmse_gbp", "mae_vs_best_pct", "n_days"]].round(1).to_string(index=False))
    print(d[["target", "model", "variant", "dm_stat", "p_value", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
