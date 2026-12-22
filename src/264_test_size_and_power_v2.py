"""Null size and power of candidate prospective tests, development data only (v2 of src/262).

Differentials d = |e_benchmark| - |e_candidate| from results/263 (positive = candidate better), for
H1 Ridge vs B2 (stronger of B1/B2 on development MAE), H2 Ridge vs B4, H3 Ridge vs B3 and HGB vs Ridge.
Tests (one-sided, 5%): DM-HLN (plain variance), DM-NW2 (Bartlett, 2 lags, t(n-1)), and fixed-b DM with a Bartlett
kernel at b=0.25 and b=1.0 whose critical values are simulated from the Kiefer-Vogelsang limit.
Sampling: moving-block bootstrap, block 7/14/28. Seasons: all days and October to December only.
Null: mean-centred differential (skew kept). Power brackets: 'shift' (d - (1-k) mean, pessimistic) and
'scale' (k*d, optimistic). Reads only dates <= 2025-09-27. Output is write-once.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).parent.parent; RES = ROOT / "results"
SEED = 20261017; REPS = 2000; NS = [30, 34, 60, 90]; BLOCKS = [7, 14, 28]; KEEP = [1.0, 0.75, 0.5, 0.25]
BS = [0.25, 1.0]; DEV_END = pd.Timestamp("2025-09-27")
PAIRS = {"H1_ridge_vs_B2": ("ridge", "B2"), "H2_ridge_vs_B4": ("ridge", "B4"), "H3_ridge_vs_B3": ("ridge", "B3"), "S_hgb_vs_ridge": ("hgb", "ridge")}

def write_new(path, body):
    with open(path, "xb") as fh: fh.write(body)

def lrv(X, M):
    """Bartlett long-run variance of each row of X (rows are mean-centred internally)."""
    n = X.shape[1]; Xc = X - X.mean(1, keepdims=True); v = (Xc ** 2).sum(1) / n
    for j in range(1, M):
        v = v + 2 * (1 - j / M) * (Xc[:, j:] * Xc[:, :-j]).sum(1) / n
    return v

def tstat(X, M):
    return X.mean(1) / np.sqrt(lrv(X, M) / X.shape[1])

def fixed_b_crit(b, rng, n=1000, paths=4000):
    z = rng.standard_normal((paths, n)); W = np.cumsum(z, 1) / np.sqrt(n); r = np.arange(1, n + 1) / n
    B = W - r * W[:, [-1]]; m = int(round(b * n))
    q = (B ** 2).mean(1) if m >= n else (B ** 2).mean(1) - (B[:, m:] * B[:, :-m]).sum(1) / n
    Q = (2 / b) * q if b < 1 else 2 * (B ** 2).mean(1)
    return float(np.quantile(W[:, -1] / np.sqrt(Q), 0.95))

def rejections(X, crits):
    n = X.shape[1]; out = {}
    hlN = X.mean(1) / np.sqrt(X.var(1, ddof=1) / n) * np.sqrt((n - 1) / n)
    out["DM_HLN"] = stats.t.sf(hlN, n - 1) < 0.05
    out["DM_NW2"] = stats.t.sf(tstat(X, 3), n - 1) < 0.05
    for b, c in crits.items():
        out[f"DM_fixedb_{b}"] = tstat(X, max(2, int(np.ceil(b * n)))) > c
    return {k: float(v.mean()) for k, v in out.items()}

def draw(d, n, block, rng):
    per = int(np.ceil(n / block)); m = len(d)
    starts = rng.integers(0, m - block + 1, (REPS, per))
    idx = (starts[:, :, None] + np.arange(block)).reshape(REPS, -1)[:, :n]
    return d[idx]

def main():
    w = pd.read_parquet(RES / "263_dev_baseline_predictions.parquet")
    assert w.date.max() <= DEV_END
    arms = ["ridge", "hgb", "B1", "B2", "B3", "B4"]; w = w.dropna(subset=arms)
    rng = np.random.default_rng(SEED); crits = {b: fixed_b_crit(b, rng) for b in BS}; rows = []
    for season, mask in [("all", np.ones(len(w), bool)), ("oct_dec", w.date.dt.month.isin([10, 11, 12]).to_numpy())]:
        sub = w[mask]
        for name, (cand, bench) in PAIRS.items():
            d = ((sub.actual_gbp - sub[bench]).abs() - (sub.actual_gbp - sub[cand]).abs()).to_numpy()
            mae_c, mae_b = (sub.actual_gbp - sub[cand]).abs().mean(), (sub.actual_gbp - sub[bench]).abs().mean()
            for block in BLOCKS:
                if len(d) < 3 * block: continue
                for n in NS:
                    scen = [("null", 0.0, "shift", d - d.mean())]
                    for k in KEEP:
                        scen.append(("power", k, "shift", d - (1 - k) * d.mean())); scen.append(("power", k, "scale", k * d))
                    for kind, k, meth, dd in scen:
                        res = rejections(draw(dd, n, block, rng), crits)
                        rows.append({"season": season, "hypothesis": name, "dev_days": len(d), "dev_gain_pct": 100 * (mae_b - mae_c) / mae_b,
                                     "lag1_ac": float(pd.Series(d).autocorr(1)), "skew": float(pd.Series(d).skew()), "block": block, "n_days": n,
                                     "scenario": kind, "gain_kept": k, "method": meth, **res})
    out = pd.DataFrame(rows); csv = RES / "264_test_size_and_power_v2.csv"; write_new(csv, out.to_csv(index=False).encode())
    man = {"script": Path(__file__).name, "seed": SEED, "reps": REPS, "fixed_b_critical_values": crits, "input": "263_dev_baseline_predictions.parquet",
           "output_sha256": hashlib.sha256(csv.read_bytes()).hexdigest()}
    write_new(RES / "264_test_size_and_power_v2_manifest.json", json.dumps(man, indent=2).encode()); print(csv); print(crits)

if __name__ == "__main__":
    main()
