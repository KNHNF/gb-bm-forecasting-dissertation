"""Measure redundancy between NESO 2-day cardinal demand and Elexon NDF.

This is a provenance and feature-design audit only. It does not fit a model,
change an evaluation split, or add a feature to the modelling table.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "neso_2_14_demand" / "archive_14dayahead_neso_20260908.csv"
NDF = ROOT / "data" / "processed" / "ndf_day_ahead_demand.csv"
RESULTS = ROOT / "results"


def summarise_neso() -> pd.DataFrame:
    raw = pd.read_csv(RAW)
    demand = raw.loc[raw["DAYSAHEAD"].eq(2)].copy()
    demand["settlementDate"] = pd.to_datetime(demand["TARGETDATE"], errors="coerce")
    demand["FORECASTDEMAND"] = pd.to_numeric(demand["FORECASTDEMAND"], errors="coerce")
    daily = demand.groupby("settlementDate")["FORECASTDEMAND"].agg(
        neso_mean="mean", neso_peak="max", neso_trough="min"
    )
    daily["neso_range"] = daily["neso_peak"] - daily["neso_trough"]
    return daily


def summarise_ndf() -> pd.DataFrame:
    ndf = pd.read_csv(NDF)
    ndf["settlementDate"] = pd.to_datetime(ndf["settlementDate"], errors="coerce")
    ndf["ndf_demand_mw"] = pd.to_numeric(ndf["ndf_demand_mw"], errors="coerce")
    daily = ndf.groupby("settlementDate")["ndf_demand_mw"].agg(
        ndf_mean="mean", ndf_peak="max", ndf_trough="min"
    )
    daily["ndf_range"] = daily["ndf_peak"] - daily["ndf_trough"]
    return daily


def main() -> None:
    matched = summarise_neso().join(summarise_ndf(), how="inner").dropna()
    pairs = [("mean", "neso_mean", "ndf_mean"), ("peak", "neso_peak", "ndf_peak"),
             ("trough", "neso_trough", "ndf_trough"), ("range", "neso_range", "ndf_range")]
    rows = []
    for measure, neso_col, ndf_col in pairs:
        rows.append({
            "measure": measure,
            "neso_column": neso_col,
            "ndf_column": ndf_col,
            "matched_days": len(matched),
            "first_date": matched.index.min().date().isoformat(),
            "last_date": matched.index.max().date().isoformat(),
            "pearson_correlation": matched[neso_col].corr(matched[ndf_col], method="pearson"),
            "spearman_correlation": matched[neso_col].rank().corr(matched[ndf_col].rank()),
            "mean_difference_mw": (matched[neso_col] - matched[ndf_col]).mean(),
            "mean_absolute_difference_mw": (matched[neso_col] - matched[ndf_col]).abs().mean(),
        })
    output = pd.DataFrame(rows)
    path = RESULTS / "69_neso_2day_vs_ndf_redundancy.csv"
    output.to_csv(path, index=False)
    print(output.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print("Decision: high redundancy is a screening result, not an incremental-performance result.")
    print("A model test is justified only if a fixed nested comparison is pre-specified on development data.")


if __name__ == "__main__":
    main()
