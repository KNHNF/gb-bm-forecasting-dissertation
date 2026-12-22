"""Granger causality check on wind curtailment cost before committing to
a full model sensitivity, same discipline applied to thermal constraint
cost (src/96): check whether the signal is genuinely predictive before
spending a rolling-refit run on it.

Monthly resolution only, so this uses monthly aggregate target cost
(summed from daily), not daily, matching the data's own resolution.
"""

from pathlib import Path

import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "wastedwind_curtailment" / "monthly_2019-2026.csv"
RESULTS = ROOT / "results"

MAX_LAG = 6


def main():
    target = pd.read_parquet(PROC / "features.parquet")
    target["settlementDate"] = pd.to_datetime(target["settlementDate"])
    target["year"] = target["settlementDate"].dt.year
    target["month"] = target["settlementDate"].dt.month
    monthly_target = target.groupby(["year", "month"])["approx_cost_gbp"].sum().reset_index()

    cw = pd.read_csv(RAW)
    merged = monthly_target.merge(cw[["year", "month", "bidCost"]], on=["year", "month"], how="inner")
    merged = merged.sort_values(["year", "month"])

    print(f"Sample: {len(merged)} months, "
          f"{merged.iloc[0]['year']}-{merged.iloc[0]['month']:02.0f} to "
          f"{merged.iloc[-1]['year']}-{merged.iloc[-1]['month']:02.0f}")

    data = merged[["approx_cost_gbp", "bidCost"]]
    print(f"\n--- Granger causality: does curtailment bidCost help predict monthly approx_cost_gbp? ---")
    result = grangercausalitytests(data, maxlag=MAX_LAG)

    rows = []
    for lag in range(1, MAX_LAG + 1):
        f_test = result[lag][0]["ssr_ftest"]
        rows.append({"lag_months": lag, "f_statistic": f_test[0], "p_value": f_test[1]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "100_granger_causality_curtailment.csv", index=False)
    print("\n--- Summary ---")
    print(out.to_string(index=False))
    print(f"\nSaved {RESULTS / '100_granger_causality_curtailment.csv'}")


if __name__ == "__main__":
    main()
