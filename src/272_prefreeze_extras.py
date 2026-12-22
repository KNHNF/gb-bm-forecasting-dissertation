"""Pre-freeze extras, development data only: (1) pin the fixed-b critical values with a large simulation; (2) B2 at an 8-day lag
(observed NESO publication lag is 6 to 8 days) against B1 and the nested pipeline; (3) power of nested vs B6 against nested vs B2.
Reads dates <= 2025-09-27; write-once output results/272_prefreeze_extras.json.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent; RES = ROOT / "results"; PROC = ROOT / "data" / "processed"
DEV_END = pd.Timestamp("2025-09-27")
s = importlib.util.spec_from_file_location("p264", ROOT / "src" / "264_test_size_and_power_v2.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)


def crit_big(b, chunks=20, n=3000, paths=10000, seed=7):
    qs = []
    for i in range(chunks):
        z = np.random.default_rng(seed + i).standard_normal((paths, n)); W = np.cumsum(z, 1) / np.sqrt(n); r = np.arange(1, n + 1) / n
        B = W - r * W[:, [-1]]; m = int(round(b * n))
        q = (B ** 2).mean(1) - (B[:, m:] * B[:, :-m]).sum(1) / n if m < n else (B ** 2).mean(1)
        Q = (2 / b) * q if b < 1 else 2 * (B ** 2).mean(1)
        qs.append(np.quantile(W[:, -1] / np.sqrt(Q), 0.95))
    return float(np.mean(qs)), float(np.std(qs))


def main():
    out_path = RES / "272_prefreeze_extras.json"
    if out_path.exists():
        raise FileExistsError(out_path)
    res = {}
    for b in (1.0, 0.25):
        c, sd = crit_big(b); res[f"crit_b{b}"] = {"mean": c, "sd_across_chunks": sd}
    feats = pd.read_parquet(PROC / "clean_daily_development_features.parquet"); feats["date"] = pd.to_datetime(feats["date"]).dt.normalize()
    feats = feats[feats.date <= DEV_END].sort_values("date"); series = feats.set_index("date")["neso_daily_cost_gbp"]
    n = pd.read_parquet(RES / "265_nested_predictions.parquet")[["date", "actual_gbp", "nested"]]
    b = pd.read_parquet(RES / "263_dev_baseline_predictions.parquet")[["date", "B1", "B2", "B3", "B4", "B6"]]
    m = n.merge(b, on="date").dropna()
    b2_8 = []
    for d in m.date:
        w = series.loc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=8)].dropna()
        b2_8.append(w.mean() if len(w) >= 4 else np.nan)
    m["B2_lag8"] = b2_8; m = m.dropna()
    mae = lambda c: float((m.actual_gbp - m[c]).abs().mean())
    res["mae"] = {c: mae(c) for c in ["nested", "B1", "B2", "B2_lag8", "B4", "B6"]}
    res["b2_lag8_vs_b1_mae_ratio"] = res["mae"]["B2_lag8"] / res["mae"]["B1"]
    rng = np.random.default_rng(20261018); crit = res["crit_b1.0"]["mean"]
    pw = {}
    for name, bench in [("H1_vs_B2", "B2"), ("H1_vs_B2_lag8", "B2_lag8"), ("alt_H1_vs_B6", "B6")]:
        d = ((m.actual_gbp - m[bench]).abs() - (m.actual_gbp - m.nested).abs()).to_numpy()
        pw[name] = {"nested_gain_pct": 100 * (1 - mae("nested") / mae(bench)), "fixed_b_t": float(P.tstat(d[None, :], len(d))[0]),
                    "lag1_autocorr": float(pd.Series(d).autocorr(1))}
        for kept in (1.0, 0.5):
            for nd in (34, 48, 90):
                r = P.rejections(P.draw(d - (1 - kept) * d.mean(), nd, 14, rng), {1.0: crit})
                pw[name][f"power_kept{kept}_n{nd}"] = r["DM_fixedb_1.0"]
    res["power"] = pw; res["matched_days"] = int(len(m))
    with open(out_path, "xb") as fh:
        fh.write(json.dumps(res, indent=2).encode())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
