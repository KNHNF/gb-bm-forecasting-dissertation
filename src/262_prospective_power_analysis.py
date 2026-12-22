"""Block-bootstrap power analysis for the prospective daily evaluation, from saved development errors only.

Uses results/234 predictions (dates <= 2025-09-27). Resamples the loss differential in blocks to
simulate n prospective days and reports how often a one-sided Diebold-Mariano test (Harvey-Leybourne-Newbold
correction, h=1) and a sign test reject at 5%, for several shrinkage factors of the observed gain.
Never reads data after the development boundary; refuses to overwrite its outputs.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).parent.parent; RES = ROOT / "results"
BOUNDARY = pd.Timestamp("2025-09-27"); SEED = 20261017; N_BOOT = 2000
NS = [20, 30, 45, 60, 90, 120]; SHRINK = [1.0, 0.75, 0.5, 0.25, 0.0]; BLOCKS = [1, 7]
PAIRS = [("wider", "ridge", "wider", "calendar_mean"), ("wider", "hist_gradient_boosting", "wider", "calendar_mean"),
         ("wider", "hist_gradient_boosting", "wider", "ridge")]

def write_new(path, body):
    with open(path, "xb") as fh: fh.write(body)

def dm_reject(d):
    n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0: return False
    stat = d.mean() / se * np.sqrt((n - 1) / n)  # HLN factor for h=1
    return stats.t.sf(stat, n - 1) < 0.05

def sign_reject(d):
    k = int((d > 0).sum()); n = int((d != 0).sum())
    return stats.binomtest(k, n, 0.5, alternative="greater").pvalue < 0.05

def simulate(d, n, block, shrink, rng):
    d = d - (1 - shrink) * d.mean()  # keeps the noise, scales the true gain
    m = len(d); starts_per = int(np.ceil(n / block)); dm = sg = 0
    for _ in range(N_BOOT):
        idx = (rng.integers(0, m - block + 1, starts_per)[:, None] + np.arange(block)).ravel()[:n]
        s = d[idx]; dm += dm_reject(s); sg += sign_reject(s)
    return dm / N_BOOT, sg / N_BOOT

def main():
    p = pd.read_parquet(RES / "234_clean_daily_development_predictions.parquet")
    assert p["date"].max() <= BOUNDARY, "development boundary breached"
    p["ae"] = (p.actual_gbp - p.prediction_gbp).abs()
    wide = p.pivot_table(index="date", columns=["group", "arm"], values="ae")
    rng = np.random.default_rng(SEED); rows = []
    for g1, a1, g2, a2 in PAIRS:
        both = wide[[(g1, a1), (g2, a2)]].dropna()
        d = (both[(g2, a2)] - both[(g1, a1)]).to_numpy()  # positive = first arm better
        ac1 = pd.Series(d).autocorr(1); mae1, mae2 = both[(g1, a1)].mean(), both[(g2, a2)].mean()
        for block in BLOCKS:
            for shrink in SHRINK:
                for n in NS:
                    pdm, psg = simulate(d, n, block, shrink, rng)
                    rows.append({"candidate": f"{g1}/{a1}", "benchmark": f"{g2}/{a2}", "matched_dev_days": len(d),
                                 "observed_mae_candidate": mae1, "observed_mae_benchmark": mae2, "observed_gain_pct": 100 * (mae2 - mae1) / mae2,
                                 "lag1_autocorr_of_differential": ac1, "block_len": block, "gain_kept": shrink, "n_days": n,
                                 "power_dm_hln": pdm, "power_sign": psg})
    out = pd.DataFrame(rows); csv = RES / "262_prospective_power_analysis.csv"
    write_new(csv, out.to_csv(index=False).encode())
    man = {"script": Path(__file__).name, "seed": SEED, "n_boot": N_BOOT, "development_boundary": str(BOUNDARY.date()),
           "input": "234_clean_daily_development_predictions.parquet", "output_sha256": hashlib.sha256(csv.read_bytes()).hexdigest()}
    write_new(RES / "262_prospective_power_analysis_manifest.json", json.dumps(man, indent=2).encode()); print(csv)

if __name__ == "__main__":
    main()
