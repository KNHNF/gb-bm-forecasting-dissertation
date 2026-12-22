"""First step of a Markov-switching model on daily GB BM cost, per
Karakatsani and Bunn (2008)'s cited precedent, applied to this
dissertation's own target. Uses statsmodels' standard
MarkovRegression implementation, not hand-rolled, per the
research-rigor skill's own recommendation to prefer a library where one
exists.

This is a diagnostic first step, not a forecasting model: does the daily
target genuinely show two (or more) statistically distinguishable
regimes in its MEAN, matching the growing-thermal-constraint-dominance
finding from tonight, before committing to building a full switching
forecast model on top of it (real future work, not started here).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def main():
    df = pd.read_parquet(PROC / "features.parquet")
    daily = df.groupby("settlementDate")["approx_cost_gbp"].sum().sort_index()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range).interpolate(limit=3).dropna()

    # log1p-style stabilisation for a heavy-tailed, sometimes-negative
    # series: same arcsinh-median approach already used elsewhere in this
    # pipeline (05_lear_baseline.py), not a new ad hoc transform.
    med = daily.median()
    mad = (daily - med).abs().median()
    y = np.arcsinh((daily.to_numpy() - med) / mad)

    print(f"Fitting 2-regime Markov switching model, {len(y)} days, "
          f"{daily.index.min().date()} to {daily.index.max().date()}")

    model = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    result = model.fit()

    print(result.summary())

    regime_probs = np.asarray(result.smoothed_marginal_probabilities)
    daily_out = pd.DataFrame({
        "date": daily.index,
        "actual_cost_gbp": daily.to_numpy(),
        "prob_regime_0": regime_probs[:, 0],
        "prob_regime_1": regime_probs[:, 1],
    })
    daily_out["regime"] = (daily_out["prob_regime_1"] > 0.5).astype(int)
    daily_out.to_csv(RESULTS / "92_markov_regime_daily.csv", index=False)

    # Real, checkable summary: what does each regime actually look like
    # in GBP terms, and does regime 1 (higher-mean, if it is) become more
    # frequent in recent years, matching the growing-dominance finding.
    for regime in (0, 1):
        mask = daily_out["regime"] == regime
        print(f"\nRegime {regime}: {mask.sum()} days "
              f"({mask.sum() / len(daily_out) * 100:.1f}%), "
              f"mean actual cost GBP {daily_out.loc[mask, 'actual_cost_gbp'].mean():,.0f}/day")

    daily_out["year"] = daily_out["date"].dt.year
    yearly_share = daily_out.groupby("year")["regime"].mean() * 100
    print("\nShare of days in the higher-numbered regime, by year:")
    print(yearly_share.to_string())
    yearly_share.to_csv(RESULTS / "92_markov_regime_yearly_share.csv")

    print(f"\nSaved {RESULTS / '92_markov_regime_daily.csv'}")
    print(f"Saved {RESULTS / '92_markov_regime_yearly_share.csv'}")


if __name__ == "__main__":
    main()
