"""Development-only baseline predictions B2 to B6 on the same blocks and embargo as the frozen 234 screen.

B2 lagged official mean: mean of the 7 official daily costs ending 15 days before D (the 234 embargo).
B3 wind and demand Ridge: WINDFOR, DGWS wind and NDF demand only.
B4 calibrated Elexon proxy: OLS of the official cost on the D-3 EBOCF+DISBSAD proxy (src/207).
B4c: B4 plus weekday dummies.  B6: equal-weight mean of B1 (234 calendar mean) and B4.
Development caveat: the proxy uses revised EBOCF values, so B4 is flattered. Dates after 2025-09-27 are never read.
Output is write-once.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent; PROC = ROOT / "data" / "processed"; EXT = ROOT / "data" / "external"; RES = ROOT / "results"
DEV_END = pd.Timestamp("2025-09-27"); LAG = 15; TARGET = "neso_daily_cost_gbp"
PHYS = ["wind_da_earliest_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]

def write_new(path, body):
    with open(path, "xb") as fh: fh.write(body)

def main():
    feats = pd.read_parquet(PROC / "clean_daily_development_features.parquet")
    feats["date"] = pd.to_datetime(feats["date"]).dt.normalize(); feats = feats[feats.date <= DEV_END].sort_values("date").reset_index(drop=True)
    proxy = pd.read_parquet(EXT / "elexon_bm_cost.parquet")[["delivery_date", "d3_elexon_bm_cost_gbp"]].rename(columns={"delivery_date": "date", "d3_elexon_bm_cost_gbp": "proxy_d3"})
    proxy["date"] = pd.to_datetime(proxy["date"]).dt.normalize()
    feats = feats.merge(proxy, on="date", how="left")
    feats["wd"] = feats["date"].dt.dayofweek
    series = feats.set_index("date")[TARGET]
    pred = pd.read_parquet(RES / "234_clean_daily_development_predictions.parquet")
    base = pred[(pred.group == "wider")]
    ridge = base[base.arm == "ridge"].set_index("date"); b1 = base[base.arm == "calendar_mean"].set_index("date")
    out = []
    for block_start, block in ridge.groupby("block_start"):
        boundary = pd.Timestamp(block_start) - pd.Timedelta(days=LAG)
        train = feats[(feats.date <= boundary)].dropna(subset=[TARGET])
        test = feats[feats.date.isin(block.index)].copy()
        # B2: official 7-day mean ending at D-15
        b2 = []
        for d in test.date:
            w = series.loc[d - pd.Timedelta(days=LAG + 6): d - pd.Timedelta(days=LAG)].dropna()
            b2.append(w.mean() if len(w) >= 4 else np.nan)
        test["B2"] = b2
        # B3
        tr3 = train.dropna(subset=PHYS)
        m3 = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 4, 25)))]).fit(tr3[PHYS], tr3[TARGET])
        test["B3"] = m3.predict(test[PHYS])
        # B4 and B4c
        tr4 = train.dropna(subset=["proxy_d3"]); te4 = test.dropna(subset=["proxy_d3"])
        if len(tr4) >= 100 and len(te4):
            m4 = LinearRegression().fit(tr4[["proxy_d3"]], tr4[TARGET]); test.loc[te4.index, "B4"] = m4.predict(te4[["proxy_d3"]])
            dm = lambda df: pd.concat([df[["proxy_d3"]], pd.get_dummies(df["wd"].astype(int), prefix="wd").reindex(columns=[f"wd_{i}" for i in range(7)], fill_value=0).astype(float)], axis=1)
            m4c = LinearRegression().fit(dm(tr4), tr4[TARGET]); test.loc[te4.index, "B4c"] = m4c.predict(dm(te4))
        test["B1"] = b1.loc[test.date, "prediction_gbp"].to_numpy()
        test["B6"] = 0.5 * (test["B1"] + test.get("B4"))
        test["block_start"] = block_start
        out.append(test[["date", TARGET, "block_start", "B1", "B2", "B3", "B4", "B4c", "B6"]])
    wide = pd.concat(out, ignore_index=True).rename(columns={TARGET: "actual_gbp"})
    wide["ridge"] = ridge.loc[wide.date, "prediction_gbp"].to_numpy()
    wide["hgb"] = base[base.arm == "hist_gradient_boosting"].set_index("date").loc[wide.date, "prediction_gbp"].to_numpy()
    assert wide.date.max() <= DEV_END
    path = RES / "263_dev_baseline_predictions.parquet"
    if path.exists(): raise FileExistsError("Refusing to overwrite")
    wide.to_parquet(path, index=False)
    arms = ["ridge", "hgb", "B1", "B2", "B3", "B4", "B4c", "B6"]
    m = wide.dropna(subset=arms)
    rows = [{"arm": a, "matched_days": len(m), "mae_gbp": float((m.actual_gbp - m[a]).abs().mean()),
             "rmse_gbp": float(np.sqrt(((m.actual_gbp - m[a]) ** 2).mean()))} for a in arms]
    met = pd.DataFrame(rows); met["rmae_vs_B1"] = met.mae_gbp / met.loc[met.arm == "B1", "mae_gbp"].iloc[0]
    csv = RES / "263_dev_baseline_metrics.csv"; write_new(csv, met.to_csv(index=False).encode())
    man = {"script": Path(__file__).name, "development_end": str(DEV_END.date()), "embargo_days": LAG, "rows": int(len(wide)), "matched_rows": int(len(m)),
           "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_new(RES / "263_dev_baseline_manifest.json", json.dumps(man, indent=2).encode()); print(met.round(3).to_string())

if __name__ == "__main__":
    main()
