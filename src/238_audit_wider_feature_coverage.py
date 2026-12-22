"""Quantify how each clean wider-source block restricts development coverage."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
INPUT = ROOT / "data" / "processed" / "clean_daily_development_features.parquet"
OUTPUT = ROOT / "results" / "238_wider_feature_coverage_attrition.csv"
DEVELOPMENT_END = pd.Timestamp("2025-09-27")
MIN_TRAIN_DAYS = 365

CORE = [
    "wind_da_earliest_mw", "da_solar_mean_mw", "da_solar_peak_mw",
    "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw",
    "ndf_peak_mw", "ndf_min_mw", "school_holiday_share",
]
BLOCKS = {
    "core": CORE,
    "core_plus_dc": CORE + ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max"],
    "core_plus_interconnector": CORE + ["ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw"],
    "core_plus_gas": CORE + ["sap_latest_p_kwh"],
    "wider_without_dc": CORE + ["ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw", "sap_latest_p_kwh"],
    "wider_without_interconnector": CORE + ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max", "sap_latest_p_kwh"],
    "wider_without_gas": CORE + ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max", "ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw"],
    "wider": CORE + ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max", "ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw", "sap_latest_p_kwh"],
}


def summarise(data: pd.DataFrame, columns: list[str], name: str) -> dict:
    eligible = data.loc[data[columns].notna().all(axis=1), "date"].sort_values().reset_index(drop=True)
    first_forecast = eligible.iloc[MIN_TRAIN_DAYS].date().isoformat() if len(eligible) > MIN_TRAIN_DAYS else None
    return {
        "feature_set": name,
        "eligible_days": len(eligible),
        "first_eligible_date": eligible.iloc[0].date().isoformat() if len(eligible) else None,
        "last_eligible_date": eligible.iloc[-1].date().isoformat() if len(eligible) else None,
        "first_possible_forecast_date_after_365_train_days": first_forecast,
        "maximum_possible_scored_days_after_365_train_days": max(0, len(eligible) - MIN_TRAIN_DAYS),
    }


def audit(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.loc[data["date"] <= DEVELOPMENT_END]
    return pd.DataFrame([summarise(data, columns, name) for name, columns in BLOCKS.items()])


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite coverage audit output")
    audit(pd.read_parquet(INPUT)).to_csv(OUTPUT, index=False)
    print(pd.read_csv(OUTPUT).to_string(index=False))


if __name__ == "__main__":
    main()
