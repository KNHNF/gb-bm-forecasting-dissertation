"""Animated chart of saved out-of-sample XGBoost h=48 forecasts against actual approximate BM cost.

Reads data/processed/predictions_xgb_h48.parquet and writes docs/figures/forecast_vs_actual.gif.
It scrolls a 7-day window across the 28 days around the costliest day in the sample.
Illustration of saved results only. It fits nothing.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "data" / "processed" / "predictions_xgb_h48.parquet")
df["t"] = df["settlementDate"] + pd.to_timedelta((df["settlementPeriod"] - 1) * 30, unit="m")
df = df.sort_values("t").reset_index(drop=True)

peak_day = df.loc[df["approx_cost_gbp"].idxmax(), "settlementDate"]
start = peak_day - pd.Timedelta(days=21)
span = df[(df["t"] >= start) & (df["t"] < start + pd.Timedelta(days=28))].reset_index(drop=True)

WINDOW, STEP = 7 * 48, 12
starts = list(range(0, len(span) - WINDOW + 1, STEP))
ymax = span[["approx_cost_gbp", "pred_xgb"]].max().max() / 1000 * 1.08

fig, ax = plt.subplots(figsize=(9, 4.5), dpi=90)
fig.patch.set_facecolor("#faf9f6")
ax.set_facecolor("#faf9f6")


def draw(i):
    ax.clear()
    ax.set_facecolor("#faf9f6")
    w = span.iloc[starts[i]:starts[i] + WINDOW]
    ax.plot(w["t"], w["bench_lag48"] / 1000, color="#b8b8b8", lw=1, label="Naive: same time yesterday")
    ax.plot(w["t"], w["approx_cost_gbp"] / 1000, color="#1f2937", lw=1.8, label="Actual approximate cost")
    ax.plot(w["t"], w["pred_xgb"] / 1000, color="#0f6b5c", lw=1.8, label="XGBoost, forecast made a day ahead")
    ax.set_ylim(0, ymax)
    ax.set_ylabel("GBP thousand per half hour")
    ax.set_title("GB balancing cost: day-ahead forecast against actual", loc="left", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.text(0.01, 0.01, "Saved out-of-sample results, Jun 2024 to Jun 2026. Illustration only, not a trading signal.",
             fontsize=7, color="#666666")


anim = FuncAnimation(fig, draw, frames=len(starts), interval=110)
out = ROOT / "docs" / "figures" / "forecast_vs_actual.gif"
anim.save(out, writer=PillowWriter(fps=9))
print("frames", len(starts), "size KB", out.stat().st_size // 1024, "peak day", peak_day.date())
