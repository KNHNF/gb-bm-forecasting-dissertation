"""Hidden Markov Model on the constraint-cost components (item G61 on the
vault's candidate list), ties src/87's spike-decomposition finding
(thermal constraints dominate spike-day cost, a strong and growing
correlation with the target) to a formal state model, the same technique
already used for the target itself (src/92), applied here to NESO's own
constraint-breakdown data directly rather than to the dissertation's
target.

Uses thermal constraint cost specifically, not the four-component total:
src/87 already established thermal constraints account for 66.9% of the
joint regression's explained effect and 91-100% of top-spike-day
component cost, the single dominant series, not an arbitrary choice.

Diagnostic only, same status as src/92: this describes the constraint-
cost series' own regime structure, it is not a new forecasting feature
(that question is already closed for thermal constraint cost at every
lag tested, src/88/89/97).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "constraint_breakdown" / "constraint_breakdown_2017-2027.csv"
RESULTS = ROOT / "results"


def main():
    cb = pd.read_csv(RAW)
    cb["Date"] = pd.to_datetime(cb["Date"], format="mixed")
    cb = cb.sort_values("Date").set_index("Date")
    thermal = cb["Thermal constraints cost"]

    full_range = pd.date_range(thermal.index.min(), thermal.index.max(), freq="D")
    thermal = thermal.reindex(full_range).interpolate(limit=3).dropna()

    med = thermal.median()
    mad = (thermal - med).abs().median()
    y = np.arcsinh((thermal.to_numpy() - med) / mad)

    print(f"Fitting 2-regime Markov switching model on thermal constraint cost, "
          f"{len(y)} days, {thermal.index.min().date()} to {thermal.index.max().date()}")

    model = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    result = model.fit()
    print(result.summary())

    regime_probs = np.asarray(result.smoothed_marginal_probabilities)
    daily_out = pd.DataFrame({
        "date": thermal.index,
        "thermal_constraint_cost_gbp": thermal.to_numpy(),
        "prob_regime_0": regime_probs[:, 0],
        "prob_regime_1": regime_probs[:, 1],
    })
    daily_out["regime"] = (daily_out["prob_regime_1"] > 0.5).astype(int)
    daily_out.to_csv(RESULTS / "105_hmm_thermal_daily.csv", index=False)

    for regime in (0, 1):
        mask = daily_out["regime"] == regime
        print(f"\nRegime {regime}: {mask.sum()} days "
              f"({mask.sum() / len(daily_out) * 100:.1f}%), "
              f"mean thermal cost GBP {daily_out.loc[mask, 'thermal_constraint_cost_gbp'].mean():,.0f}/day")

    daily_out["year"] = daily_out["date"].dt.year
    yearly_share = daily_out.groupby("year")["regime"].mean() * 100
    print("\nShare of days in the higher-cost regime, by year:")
    print(yearly_share.to_string())
    yearly_share.to_csv(RESULTS / "105_hmm_thermal_yearly_share.csv")

    # Cross-check: does the thermal-cost regime line up with the target's
    # own regime from src/92, or is this an independent state structure.
    target_regime_path = RESULTS / "92_markov_regime_daily.csv"
    if target_regime_path.exists():
        target_regime = pd.read_csv(target_regime_path, parse_dates=["date"])
        merged = daily_out.merge(target_regime[["date", "regime"]], on="date",
                                  suffixes=("_thermal", "_target"), how="inner")
        agreement = (merged["regime_thermal"] == merged["regime_target"]).mean()
        print(f"\nAgreement between thermal-cost regime and the target's own regime "
              f"(src/92), on {len(merged):,} matched days: {agreement:.1%}")
        pd.DataFrame([{"n_matched_days": len(merged), "regime_agreement_pct": agreement * 100}]).to_csv(
            RESULTS / "105_hmm_thermal_vs_target_regime_agreement.csv", index=False)

    print(f"\nSaved {RESULTS / '105_hmm_thermal_daily.csv'}")
    print(f"Saved {RESULTS / '105_hmm_thermal_yearly_share.csv'}")


if __name__ == "__main__":
    main()
