"""Score LEAR, XGBoost and LSTM on one common sample.

Scripts 05, 06 and 07 each write their own metrics, but they are not scored
on identical rows: 07's sequence builder rejects windows that straddle a data
gap, so the LSTM covers 32,266 settlement periods against LEAR/XGBoost's
32,456. A 0.6% difference in sample is small, but comparing headline MAEs
computed on different rows is not defensible in a report. This script inner-
joins the three prediction files on (settlementDate, settlementPeriod) and
recomputes every metric, plus pairwise Diebold-Mariano tests between the
models themselves rather than only against the naive benchmarks.

Inputs:  data/processed/predictions_{lear,xgb,lstm}_h{H}.parquet
Outputs: results/08_model_comparison_h{H}.csv
"""

import argparse
from itertools import combinations
from pathlib import Path

import importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "lear_baseline", Path(__file__).parent / "05_lear_baseline.py")
lear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lear)

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TARGET = lear.TARGET
KEY = ["settlementDate", "settlementPeriod"]

MODELS = {"lear": "pred_lear", "xgb": "pred_xgb", "lstm": "pred_lstm"}


def load_common(horizon: int, suffix: dict[str, str] | None = None) -> pd.DataFrame:
    suffix = suffix or {}
    frames = []
    for name, col in MODELS.items():
        p = PROC / f"predictions_{name}_h{horizon}{suffix.get(name, '')}.parquet"
        d = pd.read_parquet(p)
        keep = KEY + [col] + ([TARGET, "bench_lag48", "bench_lag336"]
                              if not frames else [])
        frames.append(d[keep])
        print(f"{name:5s}: {len(d):,} rows from {p.name}")

    common = frames[0]
    for f in frames[1:]:
        common = common.merge(f, on=KEY, how="inner")
    common = common.dropna(subset=["bench_lag48", "bench_lag336"])
    print(f"common sample: {len(common):,} settlement periods "
          f"({common['settlementDate'].nunique()} days)")
    return common


HAC_LAGS = (6, 13)
BOOT_BLOCK = 14
BOOT_REPS = 5000
BOOT_SEED = 42


def block_bootstrap_ci(d: np.ndarray, block: int = BOOT_BLOCK, reps: int = BOOT_REPS,
                       seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% moving-block bootstrap interval for the mean of the loss differential d."""
    rng = np.random.default_rng(seed)
    n = len(d)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(horizon: int, lstm_suffix: str = ""):
    df = load_common(horizon, {"lstm": lstm_suffix})
    y = df[TARGET].to_numpy()

    series = {m: df[c].to_numpy() for m, c in MODELS.items()}
    series["naive_lag48"] = df["bench_lag48"].to_numpy()
    series["naive_lag336"] = df["bench_lag336"].to_numpy()

    per_sp = lear._metrics_block(y, series, "naive_lag48")
    per_sp.insert(0, "level", "per_SP")

    agg = {"actual": (TARGET, "sum")}
    agg.update({m: (c, "sum") for m, c in MODELS.items()})
    agg.update({"naive_lag48": ("bench_lag48", "sum"),
                "naive_lag336": ("bench_lag336", "sum")})
    daily = df.groupby("settlementDate").agg(**agg)
    per_day = lear._metrics_block(daily["actual"].to_numpy(),
                                  {k: daily[k].to_numpy() for k in series},
                                  "naive_lag48")
    per_day.insert(0, "level", "per_day")

    thr = np.quantile(y, lear.SPIKE_QUANTILE)
    spike = y >= thr
    spike_rows = [{"level": "spike_top10pct", "model": m,
                   "MAE": np.mean(np.abs(y[spike] - s[spike])),
                   "RMSE": np.sqrt(np.mean((y[spike] - s[spike]) ** 2)),
                   "rMAE_vs_naive_lag48": np.nan}
                  for m, s in series.items()]
    spike_df = pd.DataFrame(spike_rows)
    ref = spike_df.loc[spike_df["model"] == "naive_lag48", "MAE"].iloc[0]
    spike_df["rMAE_vs_naive_lag48"] = spike_df["MAE"] / ref

    metrics = pd.concat([per_sp, per_day, spike_df], ignore_index=True)
    out = RESULTS / f"08_model_comparison_h{horizon}{lstm_suffix}.csv"
    metrics.to_csv(out, index=False)

    print(f"\n--- Common-sample metrics (h={horizon}, n={len(y):,}) ---")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    pairs = list(combinations(MODELS, 2))
    alpha = 0.05 / len(pairs)
    print(f"\n--- Pairwise DM between models, per-SP (NW lag={horizon}, "
          f"Bonferroni alpha={alpha:.4f}) ---")
    dm_rows = []
    for a, b in pairs:
        dm, p, dbar = lear.diebold_mariano(y - series[a], y - series[b], h=horizon)
        better = a if dbar < 0 else b
        sig = "sig" if p < alpha else "ns"
        print(f"  {a:5s} vs {b:5s}: DM={dm:7.2f}  p={p:.1e} ({sig})  "
              f"mean loss diff=GBP {dbar:,.0f}/SP  ({better} better)")
        dm_rows.append({"level": "per_SP", "model_a": a, "model_b": b,
                        "nw_lag": horizon, "dm_stat": dm, "p_value": p,
                        "significant_bonferroni": p < alpha,
                        "mean_loss_diff": dbar, "better_model": better})

    # Daily-aggregate pairwise DM. NW lag=1, not =horizon: each daily total
    # is one forecast issued one calendar day ahead of the next, so
    # consecutive daily errors do not overlap the way h=48 per-SP forecasts
    # do (same reasoning as EVALUATION_FIXES.md issue 3, applied at the
    # level the novelty claim is actually made at). This pairwise test did
    # not previously exist; "XGBoost wins at daily aggregate" had only ever
    # been stated from point-estimate MAE/rMAE, never DM-tested.
    y_day = daily["actual"].to_numpy()
    series_day = {m: daily[m].to_numpy() for m in MODELS}
    print(f"\n--- Pairwise DM between models, daily aggregate (NW lag=1, "
          f"Bonferroni alpha={alpha:.4f}) ---")
    for a, b in pairs:
        dm, p, dbar = lear.diebold_mariano(y_day - series_day[a], y_day - series_day[b], h=1)
        better = a if dbar < 0 else b
        sig = "sig" if p < alpha else "ns"
        print(f"  {a:5s} vs {b:5s}: DM={dm:7.2f}  p={p:.1e} ({sig})  "
              f"mean loss diff=GBP {dbar:,.0f}/day  ({better} better)")
        dm_rows.append({"level": "per_day", "model_a": a, "model_b": b,
                        "nw_lag": 1, "dm_stat": dm, "p_value": p,
                        "significant_bonferroni": p < alpha,
                        "mean_loss_diff": dbar, "better_model": better})

    print(f"\n--- Daily DM with HAC lags {HAC_LAGS} and {BOOT_BLOCK}-day block bootstrap "
          f"(old lag-1 p shown for comparison) ---")
    for a, b in pairs:
        e_a, e_b = y_day - series_day[a], y_day - series_day[b]
        d = np.abs(e_a) - np.abs(e_b)
        lo, hi = block_bootstrap_ci(d)
        old_p = lear.diebold_mariano(e_a, e_b, h=1)[1]
        parts = []
        for lag in HAC_LAGS:
            dm, p, dbar = lear.diebold_mariano(e_a, e_b, h=lag + 1)
            parts.append(f"lag{lag} p={p:.3f}")
            dm_rows.append({"level": "per_day_hac", "model_a": a, "model_b": b,
                            "nw_lag": lag, "dm_stat": dm, "p_value": p,
                            "significant_bonferroni": p < alpha,
                            "mean_loss_diff": dbar,
                            "better_model": a if dbar < 0 else b,
                            "boot_ci_lo": lo, "boot_ci_hi": hi})
        print(f"  {a:5s} vs {b:5s}: old p={old_p:.4f} | " + "  ".join(parts)
              + f" | boot 95% CI of mean diff GBP {lo:,.0f} to {hi:,.0f}"
              + ("  (CI includes 0)" if lo <= 0 <= hi else ""))

    dm_out = RESULTS / f"08_pairwise_dm_h{horizon}{lstm_suffix}.csv"
    pd.DataFrame(dm_rows).to_csv(dm_out, index=False)
    print(f"\nSaved {out}")
    print(f"Saved {dm_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=48, choices=[1, 48])
    ap.add_argument("--lstm-suffix", default="",
                    help="e.g. _r1 to score the daily-refit LSTM run")
    args = ap.parse_args()
    main(args.horizon, args.lstm_suffix)
