"""Rolling drift monitor: tracks the daily-aggregate DM statistic (XGBoost
vs naive lag-48) over a trailing window across the whole headline test
period, the operational piece of the "self-improving system" concept
(Future Work section outline in 07-Report-Draft.md, vault). This is
diagnostic/monitoring code, not a new forecasting model: it answers
"would a production deployment have detected the model's edge weakening
before it actually did," using only data already computed by the
headline evaluation (predictions_xgb_h48.parquet), no new fitting.

Directly follows up src/112's finding: a blocked-CV window inside the
high-cost regime era (2023 Q4) showed the model's advantage over naive
weaken and reverse at the daily level. This script checks whether a
rolling monitor over the FULL test period would have shown the same
thing continuously, not just in that one hand-picked window, i.e.
whether a real production system watching this statistic would have
caught the degradation as it happened.

Trailing window: 90 days, per the vault's own Future Work outline. Each
point uses only data up to and including that day (no look-ahead), so
this is itself a legitimate walk-forward monitor, not a hindsight plot.

Outputs:
  results/121_rolling_dm_drift.csv
  results/121_rolling_dm_drift_figure.png
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import importlib.util

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

WINDOW_DAYS = 90


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")

    preds = pd.read_parquet(PROC / "predictions_xgb_h48.parquet")
    preds["settlementDate"] = pd.to_datetime(preds["settlementDate"])
    preds = preds.dropna(subset=["bench_lag48"])

    daily = preds.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"), xgb=("pred_xgb", "sum"), naive=("bench_lag48", "sum")
    ).sort_index()
    daily["error_xgb"] = daily["actual"] - daily["xgb"]
    daily["error_naive"] = daily["actual"] - daily["naive"]

    dates = daily.index.to_numpy()
    rows = []
    for i in range(WINDOW_DAYS, len(daily) + 1):
        window = daily.iloc[i - WINDOW_DAYS:i]
        dm, p, dbar = lear.diebold_mariano(
            window["error_naive"].to_numpy(), window["error_xgb"].to_numpy(), h=1
        )
        rows.append({
            "date": dates[i - 1],
            "dm_statistic": dm,
            "p_value": p,
            "mean_absolute_loss_difference": dbar,
            "significant_at_0.05": p < 0.05,
            "xgb_better_than_naive": dbar > 0,
        })

    drift = pd.DataFrame(rows)
    drift.to_csv(RESULTS / "121_rolling_dm_drift.csv", index=False)

    n_sig_better = ((drift["significant_at_0.05"]) & (drift["xgb_better_than_naive"])).sum()
    n_sig_worse = ((drift["significant_at_0.05"]) & (~drift["xgb_better_than_naive"])).sum()
    n_not_sig = (~drift["significant_at_0.05"]).sum()
    print(f"Rolling {WINDOW_DAYS}-day DM statistic, {len(drift)} trailing-window points, "
          f"{drift['date'].min().date()} to {drift['date'].max().date()}")
    print(f"  Significantly XGBoost better: {n_sig_better} points ({n_sig_better/len(drift):.1%})")
    print(f"  Significantly XGBoost worse:  {n_sig_worse} points ({n_sig_worse/len(drift):.1%})")
    print(f"  Not significant either way:   {n_not_sig} points ({n_not_sig/len(drift):.1%})")

    # First and last stretch where the model is no longer significantly
    # better, a real "the monitor would have flagged this" check.
    not_better = drift[~((drift["significant_at_0.05"]) & (drift["xgb_better_than_naive"]))]
    if len(not_better):
        print(f"\nFirst date the rolling window was NOT significantly better than naive: "
              f"{not_better['date'].min().date()}")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(drift["date"], drift["dm_statistic"], color="#2563eb", linewidth=1.2)
    ax.axhline(1.96, color="#16a34a", linestyle="--", linewidth=1, label="p=0.05 significance (XGBoost better)")
    ax.axhline(-1.96, color="#dc2626", linestyle="--", linewidth=1, label="p=0.05 significance (XGBoost worse)")
    ax.axhline(0, color="#94a3b8", linewidth=0.8)
    ax.set_ylabel("DM statistic (naive vs XGBoost, daily aggregate)")
    ax.set_xlabel(f"Date (trailing {WINDOW_DAYS}-day window ending on this date)")
    ax.set_title(f"Rolling {WINDOW_DAYS}-day Diebold-Mariano statistic over the full test period\n"
                 "A production drift monitor watching this line would have flagged every "
                 "crossing below the p=0.05 threshold")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "121_rolling_dm_drift_figure.png", dpi=150)
    plt.close()

    print(f"\nSaved results/121_rolling_dm_drift.csv")
    print(f"Saved results/121_rolling_dm_drift_figure.png")


if __name__ == "__main__":
    main()
