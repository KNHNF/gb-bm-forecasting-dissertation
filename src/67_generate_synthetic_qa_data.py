"""Create labelled synthetic fixtures for data-pipeline checks only."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
SOURCE = ROOT / "data" / "processed" / "features.parquet"
OUTPUT = ROOT / "data" / "synthetic" / "synthetic_bm_qa.parquet"
MANIFEST = ROOT / "results" / "67_synthetic_qa_manifest.csv"


def main() -> None:
    frame = pd.read_parquet(SOURCE)
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    complete_dates = frame.groupby("settlementDate").size()
    selected_dates = complete_dates[complete_dates.eq(48)].index[:5]
    base = frame[frame["settlementDate"].isin(selected_dates)].copy()
    base["synthetic_case"] = "clean_reference"

    missing_period = base[base["settlementDate"] == selected_dates[1]].copy()
    missing_period = missing_period[missing_period["settlementPeriod"] != 24]
    missing_period["synthetic_case"] = "missing_settlement_period"

    duplicate_key = base[base["settlementDate"] == selected_dates[2]].copy()
    duplicate_key = pd.concat([duplicate_key, duplicate_key.iloc[[10]]], ignore_index=True)
    duplicate_key["synthetic_case"] = "duplicate_date_period_key"

    short_day = base[base["settlementDate"] == selected_dates[3]].iloc[:-2].copy()
    short_day["synthetic_case"] = "spring_clock_change_46_periods"

    long_day = base[base["settlementDate"] == selected_dates[4]].copy()
    extras = long_day.iloc[:2].copy()
    extras["settlementPeriod"] = [49, 50]
    long_day = pd.concat([long_day, extras], ignore_index=True)
    long_day["synthetic_case"] = "autumn_clock_change_50_periods"

    spike = base[base["settlementDate"] == selected_dates[0]].copy()
    spike["approx_cost_gbp"] = spike["approx_cost_gbp"] * 5
    spike["synthetic_case"] = "target_spike"

    feature_gap = base[base["settlementDate"] == selected_dates[0]].copy()
    feature_column = "wind_pct" if "wind_pct" in feature_gap else feature_gap.select_dtypes("number").columns[0]
    feature_gap.loc[feature_gap.index[:4], feature_column] = np.nan
    feature_gap["synthetic_case"] = f"missing_{feature_column}"

    fixture = pd.concat([base, missing_period, duplicate_key, short_day, long_day, spike, feature_gap], ignore_index=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    MANIFEST.parent.mkdir(exist_ok=True)
    fixture.to_parquet(OUTPUT, index=False)
    manifest_rows = []
    for name, group in fixture.groupby("synthetic_case"):
        manifest_rows.append({
            "synthetic_case": name,
            "rows": len(group),
            "delivery_dates": group["settlementDate"].nunique(),
            "duplicate_date_period_keys": int(group.duplicated(["settlementDate", "settlementPeriod"]).sum()),
        })
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(MANIFEST, index=False)
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()
