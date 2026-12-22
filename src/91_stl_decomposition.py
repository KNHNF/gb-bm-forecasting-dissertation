"""STL (Seasonal-Trend decomposition using Loess) on the daily target,
a principled successor to the failed month sin/cos sensitivity (src/80,
82, 83, all null or negative across LEAR/XGBoost/LSTM). Rather than
adding a raw calendar feature the model has to learn to use, STL
decomposes the series into trend, season, and residual explicitly, and
checks whether the residual (with trend and season removed) is easier to
forecast than the raw target, which would validate the seasonal-component
finding quantitatively rather than only via correlation and break tests.

Standard library (statsmodels.tsa.seasonal.STL), no new data needed.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def configure_report_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 11,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "figure.dpi": 120, "savefig.dpi": 300,
    })


def main():
    df = pd.read_parquet(PROC / "features.parquet")
    daily = df.groupby("settlementDate")["approx_cost_gbp"].sum().sort_index()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range).interpolate(limit=3)  # STL needs no NaNs; short gaps only

    print(f"Daily series: {len(daily)} days, {daily.index.min().date()} to {daily.index.max().date()}, "
          f"{daily.isna().sum()} remaining NaNs after limited interpolation")
    daily = daily.dropna()

    stl = STL(daily, period=365, robust=True)
    result = stl.fit()

    trend, seasonal, resid = result.trend, result.seasonal, result.resid
    var_total = daily.var()
    var_resid = resid.var()
    var_explained_pct = (1 - var_resid / var_total) * 100
    print(f"\nVariance in raw daily series: {var_total:,.0f}")
    print(f"Variance in STL residual (trend+season removed): {var_resid:,.0f}")
    print(f"Trend+seasonal component explains {var_explained_pct:.1f}% of daily variance")

    seasonal_amplitude = seasonal.max() - seasonal.min()
    print(f"Seasonal component amplitude (max - min): GBP {seasonal_amplitude:,.0f}/day")
    print(f"Seasonal component std dev: GBP {seasonal.std():,.0f}/day")

    out = pd.DataFrame({"date": daily.index, "actual": daily.to_numpy(),
                         "trend": trend.to_numpy(), "seasonal": seasonal.to_numpy(),
                         "resid": resid.to_numpy()})
    out.to_csv(RESULTS / "91_stl_decomposition.csv", index=False)

    configure_report_style()
    fig = result.plot()
    fig.set_size_inches(9, 7)
    fig.suptitle("STL decomposition of daily GB BM cost (approx_cost_gbp)", y=1.0)
    fig.tight_layout()
    fig.savefig(RESULTS / "91_stl_decomposition_figure.png")
    print(f"\nSaved {RESULTS / '91_stl_decomposition_figure.png'}")
    print(f"Saved {RESULTS / '91_stl_decomposition.csv'}")


if __name__ == "__main__":
    main()
