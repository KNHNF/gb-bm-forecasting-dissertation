"""Development-only h=48 factor model for the DISEBSP aggregate-cost proxy.

The proxy is exactly offer volume * System Buy Price plus absolute bid volume
* System Sell Price. This script forecasts those four components from the same
forecast-time-valid features as the availability sensitivity, then reconstructs
cost. The latest 180 matched-sample days are reserved and not evaluated.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CALIB_DAYS = 730
FINAL_RESERVE_DAYS = 180


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    availability = pd.read_parquet(PROC / "fou2t14d_day_ahead_london.parquet")
    saved = pd.read_parquet(PROC / "predictions_fou2t14d_availability_h48_full.parquet")
    for frame in (base, availability, saved):
        frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])
    availability_features = [column for column in availability if column.startswith("avail_")]
    df = base.merge(availability[["settlementDate"] + availability_features], on="settlementDate", how="inner")
    df["bid_volume_abs"] = df["totalAcceptedBidVolume"].abs()
    targets = ["totalAcceptedOfferVolume", "bid_volume_abs", "systemBuyPrice", "systemSellPrice"]
    features = lear.admissible_features(df, 48) + availability_features
    df = df.dropna(subset=features + targets + [lear.TARGET]).sort_values(["settlementDate", "settlementPeriod"])
    direct = saved.loc[saved["model"] == "availability", ["settlementDate", "settlementPeriod", "prediction"]]
    df = df.merge(direct.rename(columns={"prediction": "availability_xgb"}), on=["settlementDate", "settlementPeriod"], how="inner")
    dates = df["settlementDate"].drop_duplicates().sort_values().to_numpy()
    # Eligibility is determined by the 730-calendar-day train filter below.
    # The availability archive has fewer than 730 observed target dates.
    validation_dates = dates[:-FINAL_RESERVE_DAYS]
    rows = []
    for index, day in enumerate(validation_dates, start=1):
        train = df[(df["settlementDate"] >= day - pd.Timedelta(days=CALIB_DAYS)) & (df["settlementDate"] < day)]
        test = df[df["settlementDate"] == day].copy()
        if len(train) < 1000 or test.empty:
            continue
        predicted = {}
        for target in targets:
            model = XGBRegressor(**xgb.XGB_PARAMS)
            model.fit(train[features], train[target])
            predicted[target] = model.predict(test[features])
        factor = (
            predicted["totalAcceptedOfferVolume"] * predicted["systemBuyPrice"]
            + predicted["bid_volume_abs"] * predicted["systemSellPrice"]
        )
        rows.append(pd.DataFrame({
            "settlementDate": test["settlementDate"].to_numpy(),
            "settlementPeriod": test["settlementPeriod"].to_numpy(),
            "actual": test[lear.TARGET].to_numpy(),
            "availability_xgb": test["availability_xgb"].to_numpy(),
            "lag48": test["approx_cost_gbp_lag48"].to_numpy(),
            "factor_prediction": factor,
        }))
        if index % 25 == 0:
            print(f"{index}/{len(validation_dates)} validation days", flush=True)

    if not rows:
        raise ValueError("No validation days had a complete 730-calendar-day training window.")
    output = pd.concat(rows, ignore_index=True)
    daily = output.groupby("settlementDate").sum(numeric_only=True).reset_index()
    metrics = []
    for level, frame in (("per_SP", output), ("per_day", daily)):
        for model in ("availability_xgb", "lag48", "factor_prediction"):
            error = frame["actual"] - frame[model]
            metrics.append({"level": level, "model": model, "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(frame)})
    dm = lear.diebold_mariano(
        daily["actual"] - daily["availability_xgb"], daily["actual"] - daily["factor_prediction"], h=1
    )
    dm_out = pd.DataFrame([{
        "comparison": "availability_xgb_vs_factor_prediction", "dm_statistic": dm[0],
        "p_value": dm[1], "mean_absolute_loss_difference": dm[2], "n_days": len(daily),
    }])
    output.to_parquet(PROC / "predictions_component_factor_validation.parquet", index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / "63_component_factor_validation_metrics.csv", index=False)
    dm_out.to_csv(RESULTS / "63_component_factor_validation_dm.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(dm_out.to_string(index=False))


if __name__ == "__main__":
    main()
