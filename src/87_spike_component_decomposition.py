"""Decompose each top-decile spike day into its actual cost components,
using NESO's own Constraint Breakdown Costs and Volume dataset (fetched
2026-09-16, 72_fetch_constraint_breakdown.py), instead of searching for a
single named news cause per day (tried, mostly unsuccessful, see
Events-Register-2026-09-16.md in the vault).

Karan's framing: a spike is likely a combination of multiple factors
(thermal constraints, voltage constraints, system inertia, reducing
largest loss), each with its own share of that day's cost, not one
discrete cause. This computes exactly that share, from real published
data, for every spike day, not a speculative attribution.

Note: NESO's constraint-breakdown cost is a different (narrower) series
than this dissertation's approx_cost_gbp target (constraint-breakdown
covers specific balancing-service cost categories only). The decomposition
below is diagnostic context for the target's own spike days, not a claim
that these categories sum to approx_cost_gbp.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "constraint_breakdown" / "constraint_breakdown_2017-2027.csv"
RESULTS = ROOT / "results"

COMPONENTS = ["Reducing largest loss cost", "Increasing system inertia cost",
              "Voltage constraints cost", "Thermal constraints cost"]


def main():
    target = pd.read_parquet(PROC / "features.parquet")
    daily_target = target.groupby("settlementDate")["approx_cost_gbp"].sum().reset_index()

    cb = pd.read_csv(RAW)
    cb["Date"] = pd.to_datetime(cb["Date"], format="mixed")
    cb["total_component_cost"] = cb[COMPONENTS].sum(axis=1)
    for c in COMPONENTS:
        cb[c.replace(" cost", "_pct")] = cb[c] / cb["total_component_cost"] * 100

    # Proper correlation across the FULL matched sample first, not just the
    # extreme top-15 days, which would be a biased, cherry-picked view.
    merged_full = daily_target.merge(cb, left_on="settlementDate", right_on="Date", how="inner")
    print(f"Full matched sample for correlation: {len(merged_full):,} days, "
          f"{merged_full['settlementDate'].min().date()} to {merged_full['settlementDate'].max().date()}")

    print("\n--- Pearson and Spearman correlation, each component vs daily approx_cost_gbp ---")
    corr_rows = []
    for c in COMPONENTS:
        pearson = merged_full["approx_cost_gbp"].corr(merged_full[c])
        spearman = merged_full["approx_cost_gbp"].corr(merged_full[c], method="spearman")
        corr_rows.append({"component": c, "pearson": pearson, "spearman": spearman})
        print(f"  {c:35s} pearson={pearson:.3f}  spearman={spearman:.3f}")
    pd.DataFrame(corr_rows).to_csv(RESULTS / "87_spike_component_correlation.csv", index=False)

    # Variance explained: fit target ~ four components jointly, report each
    # component's standardised coefficient as a genuine "share of effect,"
    # not just a bivariate correlation which ignores the other components.
    X = merged_full[COMPONENTS].to_numpy()
    Xz = (X - X.mean(axis=0)) / X.std(axis=0)
    y = merged_full["approx_cost_gbp"].to_numpy()
    yz = (y - y.mean()) / y.std()
    reg = LinearRegression().fit(Xz, yz)
    r2 = reg.score(Xz, yz)
    print(f"\nJoint linear fit, target ~ 4 components (standardised): R^2 = {r2:.3f}")
    coef_abs_sum = np.abs(reg.coef_).sum()
    coef_rows = []
    for c, coef in zip(COMPONENTS, reg.coef_):
        share = abs(coef) / coef_abs_sum * 100
        coef_rows.append({"component": c, "standardised_coef": coef, "share_of_explained_effect_pct": share})
        print(f"  {c:35s} std_coef={coef:+.3f}  share_of_explained_effect={share:.1f}%")
    coef_df = pd.DataFrame(coef_rows)
    coef_df.loc[len(coef_df)] = ["(joint model R^2)", r2, np.nan]
    coef_df.to_csv(RESULTS / "87_spike_component_regression.csv", index=False)

    # The correlation strength itself is not assumed stable: check by year
    # and by season, the same discipline applied to every other finding
    # tonight (a single whole-sample statistic can hide real regime
    # variation, exactly what the deseasonalised break test was about).
    merged_full["year"] = merged_full["settlementDate"].dt.year
    merged_full["season"] = merged_full["settlementDate"].dt.month % 12 // 3
    season_names = {0: "DJF_winter", 1: "MAM_spring", 2: "JJA_summer", 3: "SON_autumn"}
    merged_full["season"] = merged_full["season"].map(season_names)

    print("\n--- Thermal-constraint correlation with target, by year ---")
    year_rows = []
    for yr, grp in merged_full.groupby("year"):
        if len(grp) < 20:
            continue
        p = grp["approx_cost_gbp"].corr(grp["Thermal constraints cost"])
        s = grp["approx_cost_gbp"].corr(grp["Thermal constraints cost"], method="spearman")
        year_rows.append({"year": yr, "n_days": len(grp), "pearson": p, "spearman": s})
        print(f"  {yr}: n={len(grp):4d}  pearson={p:.3f}  spearman={s:.3f}")
    pd.DataFrame(year_rows).to_csv(RESULTS / "87_thermal_correlation_by_year.csv", index=False)

    print("\n--- Thermal-constraint correlation with target, by season ---")
    season_rows = []
    for szn, grp in merged_full.groupby("season"):
        p = grp["approx_cost_gbp"].corr(grp["Thermal constraints cost"])
        s = grp["approx_cost_gbp"].corr(grp["Thermal constraints cost"], method="spearman")
        season_rows.append({"season": szn, "n_days": len(grp), "pearson": p, "spearman": s})
        print(f"  {szn:12s}: n={len(grp):4d}  pearson={p:.3f}  spearman={s:.3f}")
    pd.DataFrame(season_rows).to_csv(RESULTS / "87_thermal_correlation_by_season.csv", index=False)

    daily_target = daily_target.sort_values("approx_cost_gbp", ascending=False)
    test_start = daily_target["settlementDate"].max() - pd.DateOffset(years=2)
    test_top = daily_target[daily_target["settlementDate"] > test_start].head(15)
    full_top = daily_target.head(15)

    for label, top in (("full_sample_top15", full_top), ("test_window_top15", test_top)):
        merged = top.merge(cb, left_on="settlementDate", right_on="Date", how="left")
        cols = (["settlementDate", "approx_cost_gbp", "total_component_cost"]
                + [c.replace(" cost", "_pct") for c in COMPONENTS])
        out = merged[cols]
        out_path = RESULTS / f"87_spike_decomposition_{label}.csv"
        out.to_csv(out_path, index=False)
        print(f"\n=== {label} ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
        matched = merged["Date"].notna().sum()
        print(f"matched {matched}/{len(top)} spike days to constraint-breakdown data")


if __name__ == "__main__":
    main()
