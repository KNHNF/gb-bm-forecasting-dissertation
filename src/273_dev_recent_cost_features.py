"""Development-only exploration: does adding recent-cost information to Ridge (wider) help? Three pre-named variants, no tuning.

V0 Ridge wider (as src/234). V1 adds the mean of the 7 official daily costs ending at D-8 (published by then, observed lag 6 to 8 days).
V2 adds the live-capturable Elexon EBOCF+DISBSAD D-3 proxy. V3 adds both. Same blocks (src/234 wider blocks), 15-day label embargo,
median imputation, standardisation, RidgeCV. Reads dates <= 2025-09-27; write-once output. Exploratory: three variants only, selection risk stated.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent; RES = ROOT / "results"; PROC = ROOT / "data" / "processed"; EXT = ROOT / "data" / "external"
DEV_END = pd.Timestamp("2025-09-27"); LAG = 15; TARGET = "neso_daily_cost_gbp"
s = importlib.util.spec_from_file_location("p264", ROOT / "src" / "264_test_size_and_power_v2.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
CAL = ["day_of_week", "dow_sin", "dow_cos", "month_sin", "month_cos"]
CORE = CAL + ["school_holiday_share", "wind_da_earliest_mw", "da_solar_mean_mw", "da_solar_peak_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]
WIDER = CORE + ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max", "ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw", "sap_latest_p_kwh"]
VARIANTS = {"V0": [], "V1": ["lag8_mean7"], "V2": ["proxy_d3"], "V3": ["lag8_mean7", "proxy_d3"]}


def model():
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 4, 25)))])


def main():
    out_path = RES / "273_dev_recent_cost_features.json"
    if out_path.exists():
        raise FileExistsError(out_path)
    f = pd.read_parquet(PROC / "clean_daily_development_features.parquet"); f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    f = f[f.date <= DEV_END].sort_values("date").reset_index(drop=True)
    ser = f.set_index("date")[TARGET]
    f["lag8_mean7"] = [ser.loc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=8)].dropna().mean() if len(ser.loc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=8)].dropna()) >= 4 else np.nan for d in f.date]
    px = pd.read_parquet(EXT / "elexon_bm_cost.parquet")[["delivery_date", "d3_elexon_bm_cost_gbp"]].rename(columns={"delivery_date": "date", "d3_elexon_bm_cost_gbp": "proxy_d3"})
    px["date"] = pd.to_datetime(px["date"]).dt.normalize(); f = f.merge(px, on="date", how="left")
    ref = pd.read_parquet(RES / "234_clean_daily_development_predictions.parquet"); ref = ref[(ref.group == "wider") & (ref.arm == "ridge")]
    rows = []
    for t, blk in ref.groupby("block_start"):
        t = pd.Timestamp(t); test = f[f.date.isin(blk.date)]
        train = f[(f.date <= t - pd.Timedelta(days=LAG))].dropna(subset=WIDER + [TARGET])
        rec = pd.DataFrame({"date": test.date.to_numpy(), "actual": test[TARGET].to_numpy()})
        for v, extra in VARIANTS.items():
            cols = WIDER + extra
            rec[v] = model().fit(train[cols], train[TARGET]).predict(test[cols])
        rows.append(rec)
    m = pd.concat(rows, ignore_index=True); assert m.date.max() <= DEV_END
    rng = np.random.default_rng(20261019); crit = 3.77; res = {"matched_days": int(len(m)), "variants": {}}
    base_ae = (m.actual - m.V0).abs().to_numpy()
    for v in VARIANTS:
        ae = (m.actual - m[v]).abs().to_numpy(); d = base_ae - ae
        rb = np.array([ae[i].mean() / base_ae[i].mean() for i in P.draw(np.arange(len(d)), len(d), 14, rng)[:1500]])
        res["variants"][v] = {"mae": float(ae.mean()), "ratio_vs_V0": float(ae.mean() / base_ae.mean()), "ci95": [float(np.quantile(rb, .025)), float(np.quantile(rb, .975))],
                              "fixed_b_t_vs_V0": float(P.tstat(d[None, :], len(d))[0]) if v != "V0" else None, "crit": crit}
    with open(out_path, "xb") as fh:
        fh.write(json.dumps(res, indent=2).encode())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
