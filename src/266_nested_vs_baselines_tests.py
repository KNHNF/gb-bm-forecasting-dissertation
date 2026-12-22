"""Development-only tests of the nested pipeline (results/265) against baselines B2, B3, B4, B1 and the fixed Ridge arm.

Fixed-b Diebold-Mariano (Bartlett kernel, b=1.0, one-sided 5%, critical value simulated as in src/264), MAE ratio with a
moving-block bootstrap 95% interval (block 14), and the same MAE ratio after dropping the three largest positive differential days.
Boundary 2025-09-27; write-once output.
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent.parent; RES = ROOT / "results"
s = importlib.util.spec_from_file_location("p264", ROOT / "src" / "264_test_size_and_power_v2.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)

def main():
    n = pd.read_parquet(RES / "265_nested_predictions.parquet")[["date", "actual_gbp", "nested"]]
    b = pd.read_parquet(RES / "263_dev_baseline_predictions.parquet")[["date", "ridge", "hgb", "B1", "B2", "B3", "B4", "B6"]]
    m = n.merge(b, on="date").dropna().sort_values("date"); assert m.date.max() <= pd.Timestamp("2025-09-27")
    rng = np.random.default_rng(20261017); crit = P.fixed_b_crit(1.0, rng, n=2000, paths=20000); crit25 = P.fixed_b_crit(0.25, rng, n=2000, paths=20000); rows = []
    for bench in ["B2", "B1", "B4", "B6", "B3", "ridge", "hgb"]:
        ae_c = (m.actual_gbp - m.nested).abs().to_numpy(); ae_b = (m.actual_gbp - m[bench]).abs().to_numpy(); d = ae_b - ae_c
        t = float(P.tstat(d[None, :], len(d))[0]); t25 = float(P.tstat(d[None, :], int(np.ceil(0.25 * len(d))))[0]); ratio = ae_c.mean() / ae_b.mean()
        idx = P.draw(np.arange(len(d)), len(d), 14, rng)
        rb = np.array([ae_c[i].mean() / ae_b[i].mean() for i in idx[:1500]])
        keep = np.ones(len(d), bool); keep[np.argsort(-d)[:3]] = False
        rows.append({"candidate": "nested", "benchmark": bench, "days": len(d), "mae_candidate": ae_c.mean(), "mae_benchmark": ae_b.mean(),
                     "mae_ratio": ratio, "ratio_ci95_lo": np.quantile(rb, .025), "ratio_ci95_hi": np.quantile(rb, .975),
                     "ratio_excl_top3": ae_c[keep].mean() / ae_b[keep].mean(), "fixed_b_t": t, "fixed_b_crit_5pct": crit, "reject_one_sided_5pct": bool(t > crit), "fixed_b025_t": t25, "fixed_b025_crit_5pct": crit25, "reject_b025": bool(t25 > crit25)})
    out = pd.DataFrame(rows); path = RES / "266_nested_vs_baselines_tests.csv"
    with open(path, "xb") as fh: fh.write(out.to_csv(index=False).encode())
    print(out.round(3).to_string())

if __name__ == "__main__":
    main()
