"""Granger causality test: does thermal constraint cost's history help
predict the daily target beyond the target's own history? Formally
settles the "contemporaneous, not predictive" reading from the SHAP
result (src/88, src/89): high in-sample SHAP importance with no held-out
DM benefit suggested the feature is contemporaneous, not a genuine
leading indicator. This tests that directly, with a standard,
established econometric method (statsmodels.tsa.stattools.grangercausalitytests),
not hand-rolled.
"""

from pathlib import Path

import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "constraint_breakdown" / "constraint_breakdown_2017-2027.csv"
RESULTS = ROOT / "results"

MAX_LAG = 7


def main():
    target = pd.read_parquet(PROC / "features.parquet")
    daily_target = target.groupby("settlementDate")["approx_cost_gbp"].sum().reset_index()
    daily_target["settlementDate"] = pd.to_datetime(daily_target["settlementDate"])

    cb = pd.read_csv(RAW)
    cb["Date"] = pd.to_datetime(cb["Date"], format="mixed")
    cb = cb[["Date", "Thermal constraints cost"]].rename(columns={"Date": "settlementDate"})

    merged = daily_target.merge(cb, on="settlementDate", how="inner").sort_values("settlementDate")
    full_range = pd.date_range(merged["settlementDate"].min(), merged["settlementDate"].max(), freq="D")
    merged = merged.set_index("settlementDate").reindex(full_range).interpolate(limit=3).dropna()

    print(f"Sample: {len(merged)} days, {merged.index.min().date()} to {merged.index.max().date()}")

    data = merged[["approx_cost_gbp", "Thermal constraints cost"]]
    print(f"\n--- Granger causality: does Thermal constraint cost help predict approx_cost_gbp? ---")
    print(f"(statsmodels ordering: does column 2's history help predict column 1, beyond column 1's own history)")
    result = grangercausalitytests(data, maxlag=MAX_LAG)

    rows = []
    for lag in range(1, MAX_LAG + 1):
        f_test = result[lag][0]["ssr_ftest"]
        rows.append({"lag_days": lag, "f_statistic": f_test[0], "p_value": f_test[1]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "96_granger_causality_thermal.csv", index=False)
    print("\n--- Summary ---")
    print(out.to_string(index=False))
    print(f"\nSaved {RESULTS / '96_granger_causality_thermal.csv'}")


if __name__ == "__main__":
    main()
