"""Nested rolling-origin evaluation: configuration choice uses only data available before each refit.

At every 234 block start t the pipeline chooses among candidate configurations using an inner validation window of
labels that are at least 15 days old (training labels <= t-150, validation dates in (t-135, t-15], wider-complete dates only),
refits the chosen configuration on all labels <= t-15 and predicts the block. This removes the selection contamination of the
feature-group, DC and model choices made on the evaluation dates themselves. Development boundary 2025-09-27; write-once.
Candidates: calendar_mean, and Ridge/HGB on core, wider and wider-without-DC features.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent; PROC = ROOT / "data" / "processed"; RES = ROOT / "results"
DEV_END = pd.Timestamp("2025-09-27"); LAG = 15; VAL_DAYS = 120; MIN_TRAIN = 200; MIN_VAL = 20; TARGET = "neso_daily_cost_gbp"
CAL = ["day_of_week", "dow_sin", "dow_cos", "month_sin", "month_cos"]
CORE = CAL + ["school_holiday_share", "wind_da_earliest_mw", "da_solar_mean_mw", "da_solar_peak_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]
DC = ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max"]
NODC = CORE + ["ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw", "sap_latest_p_kwh"]
WIDER = NODC + DC
FEATS = {"core": CORE, "wider_nodc": NODC, "wider": WIDER}
CONFIGS = ["calendar_mean"] + [f"{m}_{g}" for g in FEATS for m in ("ridge", "hgb")]

def write_new(path, body):
    with open(path, "xb") as fh: fh.write(body)

def model(kind):
    if kind == "ridge":
        return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 4, 25)))])
    return Pipeline([("i", SimpleImputer(strategy="median")), ("m", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42))])

def fit_predict(cfg, train, test):
    if cfg == "calendar_mean":
        means = train.groupby(["day_of_week", train.date.dt.month])[TARGET].mean(); fb = train[TARGET].mean()
        return np.array([means.get((int(r.day_of_week), int(r.date.month)), fb) for r in test.itertuples()])
    kind, g = cfg.split("_", 1); cols = FEATS[g]
    tr = train.dropna(subset=cols + [TARGET])
    if len(tr) < MIN_TRAIN: return None
    return model(kind).fit(tr[cols], tr[TARGET]).predict(test[cols])

def main():
    f = pd.read_parquet(PROC / "clean_daily_development_features.parquet")
    f["date"] = pd.to_datetime(f["date"]).dt.normalize(); f = f[f.date <= DEV_END].sort_values("date").reset_index(drop=True)
    wid_complete = f.dropna(subset=WIDER + [TARGET]); wid_complete = wid_complete[wid_complete.is_wider_complete]
    ref = pd.read_parquet(RES / "234_clean_daily_development_predictions.parquet"); ref = ref[(ref.group == "wider") & (ref.arm == "ridge")]
    preds, choices = [], []
    for t, blk in ref.groupby("block_start"):
        t = pd.Timestamp(t); test = f[f.date.isin(blk.date)]
        val_start, val_end = t - pd.Timedelta(days=LAG + VAL_DAYS - 1), t - pd.Timedelta(days=LAG)
        val = wid_complete[wid_complete.date.between(val_start, val_end)]
        vtrain = f[f.date <= val_start - pd.Timedelta(days=LAG)]
        scores = {}
        if len(val) >= MIN_VAL:
            for c in CONFIGS:
                p = fit_predict(c, vtrain, val)
                if p is not None: scores[c] = float(np.abs(val[TARGET].to_numpy() - p).mean())
        chosen = min(scores, key=scores.get) if scores else "ridge_core"
        p = fit_predict(chosen, f[f.date <= t - pd.Timedelta(days=LAG)], test)
        if p is None: chosen = "calendar_mean"; p = fit_predict(chosen, f[f.date <= t - pd.Timedelta(days=LAG)], test)
        preds.append(pd.DataFrame({"date": test.date.to_numpy(), "actual_gbp": test[TARGET].to_numpy(), "nested": p, "chosen": chosen, "block_start": t}))
        choices.append({"block_start": t, "chosen": chosen, "val_days": len(val), **{f"val_mae_{k}": v for k, v in scores.items()}})
    out = pd.concat(preds, ignore_index=True); assert out.date.max() <= DEV_END
    ch = pd.DataFrame(choices)
    pp, cp = RES / "265_nested_predictions.parquet", RES / "265_nested_choices.csv"
    if pp.exists() or cp.exists(): raise FileExistsError("Refusing to overwrite")
    out.to_parquet(pp, index=False); write_new(cp, ch.to_csv(index=False).encode())
    base = pd.read_parquet(RES / "263_dev_baseline_predictions.parquet")[["date", "ridge", "hgb", "B1", "B2", "B3", "B4"]]
    m = out.merge(base, on="date").dropna()
    res = {a: float((m.actual_gbp - m[a]).abs().mean()) for a in ["nested", "ridge", "hgb", "B1", "B2", "B3", "B4"]}
    man = {"script": Path(__file__).name, "matched_days": int(len(m)), "mae": res, "chosen_counts": ch.chosen.value_counts().to_dict(),
           "predictions_sha256": hashlib.sha256(pp.read_bytes()).hexdigest()}
    write_new(RES / "265_nested_manifest.json", json.dumps(man, indent=2).encode()); print(json.dumps(man, indent=2))

if __name__ == "__main__":
    main()
