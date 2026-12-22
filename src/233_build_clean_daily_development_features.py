"""Build a source-gated daily development table after retirement of experiment 228.

The table contains no realised-cost feature and no latest-only market outcome.
It is not a model result or a new final-evaluation protocol.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
OUT = PROC / "clean_daily_development_features.parquet"
CUTOFF_RULE = "headline_london_D0"

CORE = [
    "wind_da_earliest_mw", "da_solar_mean_mw", "da_solar_peak_mw",
    "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw",
    "ndf_peak_mw", "ndf_min_mw", "school_holiday_share",
]
WIDER = CORE + [
    "dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max",
    "ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw",
    "sap_latest_p_kwh",
]
BR = WIDER + [
    "br_pos_req_mean_mw", "br_pos_req_max_mw", "br_neg_req_mean_mw", "br_neg_req_max_mw",
]

SOURCES = {
    "wind": ("elexon_fuel_and_wind.parquet", ["wind_da_earliest_mw"]),
    "dgws": ("elexon_solar_wind_forecast.parquet", ["da_solar_mean_mw", "da_solar_peak_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw"]),
    "ndf": ("elexon_demand_forecast.parquet", ["ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]),
    "school": ("school_holidays.parquet", ["school_holiday_share"]),
    "dc": ("dc_4day_forecast.parquet", ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max"]),
    "ic": ("ic_trades.parquet", ["ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw"]),
    "gas": ("gas_sap.parquet", ["sap_latest_p_kwh"]),
    "br": ("br_requirement_forecast.parquet", ["br_pos_req_mean_mw", "br_pos_req_max_mw", "br_neg_req_mean_mw", "br_neg_req_max_mw"]),
}


def normalise_source(name: str, frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy().rename(columns={"delivery_date": "date"})
    required = {"date", "source_available_at_utc", "cutoff_utc", "cutoff_rule", *columns}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame["date"].duplicated().any():
        raise ValueError(f"{name} has duplicate delivery dates")
    used = frame.loc[frame[columns].notna().any(axis=1)].copy()
    calendar_known = name == "school" and "asof_basis" in used and used["asof_basis"].eq("calendar_known_in_advance").all()
    if not calendar_known:
        available = pd.to_datetime(used["source_available_at_utc"], utc=True)
        cutoff = pd.to_datetime(used["cutoff_utc"], utc=True)
        if available.isna().any() or cutoff.isna().any() or not (available < cutoff).all():
            raise ValueError(f"{name} contains values without pre-cut-off availability")
    if not used["cutoff_rule"].eq(CUTOFF_RULE).all():
        raise ValueError(f"{name} has a different cut-off rule")
    return frame[["date", *columns]].copy()


def build(target: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    target = target.copy()
    target["date"] = pd.to_datetime(target["date"]).dt.normalize()
    target = target.loc[target["is_complete_settlement_day"]].copy()
    if target["date"].duplicated().any():
        raise ValueError("target has duplicate complete settlement dates")
    out = target[["date", "neso_daily_cost_gbp"]].sort_values("date").reset_index(drop=True)
    for name, (_, columns) in SOURCES.items():
        source = normalise_source(name, sources[name], columns)
        if name == "gas":
            raw = sources[name].rename(columns={"delivery_date": "date"}).copy()
            raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
            source = source.merge(raw[["date", "sap_source"]], on="date", how="left")
            source.loc[source["sap_source"].ne("national_gas_first_published"), columns] = np.nan
            source = source.drop(columns="sap_source")
        out = out.merge(source, on="date", how="left", validate="one_to_one")
    out["day_of_week"] = out["date"].dt.dayofweek
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["date"].dt.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["date"].dt.month / 12)
    out["is_core_complete"] = out[CORE].notna().all(axis=1)
    out["is_wider_complete"] = out[WIDER].notna().all(axis=1)
    out["is_br_complete"] = out[BR].notna().all(axis=1)
    out["cutoff_rule"] = CUTOFF_RULE
    return out


def load_sources() -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(EXT / file_name) for name, (file_name, _) in SOURCES.items()}


def window_summary(frame: pd.DataFrame, flag: str) -> dict:
    eligible = frame.loc[frame[flag]]
    return {
        "rows": int(len(eligible)),
        "date_min": str(eligible["date"].min().date()) if len(eligible) else None,
        "date_max": str(eligible["date"].max().date()) if len(eligible) else None,
    }


def main() -> None:
    frame = build(pd.read_parquet(PROC / "neso_daily_target.parquet"), load_sources())
    frame.to_parquet(OUT, index=False)
    summary = {
        "core": window_summary(frame, "is_core_complete"),
        "wider": window_summary(frame, "is_wider_complete"),
        "br": window_summary(frame, "is_br_complete"),
        "cutoff_rule": CUTOFF_RULE,
        "scope": "development feature table only, no model selection or holdout evaluation",
    }
    OUT.with_suffix(".meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
