"""Fixed h=48 availability sensitivity with Elexon APX day-ahead price."""

import importlib.util
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    lear = load("05_lear_baseline.py", "lear")
    xgb = load("06_xgboost_model.py", "xgb")
    base = pd.read_parquet(PROC / "features.parquet")
    availability = pd.read_parquet(PROC / "fou2t14d_day_ahead_london.parquet")
    apx = pd.read_parquet(PROC / "apx_day_ahead_price.parquet")
    for frame in (base, availability, apx):
        frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])

    base_counts = base.groupby("settlementDate").size().rename("base_period_count")
    apx_counts = apx.groupby("settlementDate").size().rename("apx_period_count")
    valid_dates = pd.concat([base_counts, apx_counts], axis=1).query(
        "base_period_count == apx_period_count and base_period_count in [46, 48]"
    ).index
    availability_features = [column for column in availability if column.startswith("avail_")]
    df = (
        base[base["settlementDate"].isin(valid_dates)]
        .merge(availability[["settlementDate"] + availability_features], on="settlementDate", how="inner")
        .merge(
            apx[["settlementDate", "settlementPeriod", "apx_day_ahead_price"]],
            on=["settlementDate", "settlementPeriod"],
            how="inner",
            validate="one_to_one",
        )
    )
    baseline_features = lear.admissible_features(df, 48)
    availability_features = baseline_features + availability_features
    apx_features = availability_features + ["apx_day_ahead_price"]
    df = df.dropna(subset=apx_features + [lear.TARGET]).sort_values(
        ["settlementDate", "settlementPeriod"]
    ).reset_index(drop=True)
    retained = df.groupby("settlementDate").size()
    if not retained.isin([46, 48]).all():
        raise ValueError("A retained APX day does not align with the base settlement-period structure.")
    if df.duplicated(["settlementDate", "settlementPeriod"]).any():
        raise ValueError("APX merge produced duplicate settlement-period keys.")

    dates = retained.index.sort_values()
    test_dates = dates[dates > dates[-1] - pd.DateOffset(years=lear.TEST_YEARS)]
    outputs = []
    started = time.time()
    for index, day in enumerate(test_dates, start=1):
        train = df[(df.settlementDate >= day - pd.Timedelta(days=lear.CALIB_DAYS)) & (df.settlementDate < day)]
        test = df[df.settlementDate == day]
        if len(train) < 1000 or test.empty:
            continue
        for name, features in (("availability", availability_features), ("availability_plus_apx", apx_features)):
            model = XGBRegressor(**xgb.XGB_PARAMS)
            model.fit(train[features].to_numpy(), train[lear.TARGET].to_numpy())
            result = test[["settlementDate", "settlementPeriod", lear.TARGET]].copy()
            result["model"] = name
            result["prediction"] = model.predict(test[features].to_numpy())
            outputs.append(result)
        if index % 25 == 0:
            rate = (time.time() - started) / index
            (RESULTS / "65_apx_availability_h48_progress.txt").write_text(
                f"{index}/{len(test_dates)} daily fits completed\n", encoding="utf-8"
            )
            print(f"{index}/{len(test_dates)} days, ~{rate * (len(test_dates) - index) / 60:.0f} min left", flush=True)

    predictions = pd.concat(outputs, ignore_index=True)
    pivot = predictions.pivot(
        index=["settlementDate", "settlementPeriod", lear.TARGET], columns="model", values="prediction"
    ).reset_index()
    daily = pivot.groupby("settlementDate").agg(
        actual=(lear.TARGET, "sum"),
        availability=("availability", "sum"),
        availability_plus_apx=("availability_plus_apx", "sum"),
    ).reset_index()
    rows = []
    for level, frame, target in (("per_SP", pivot, lear.TARGET), ("per_day", daily, "actual")):
        actual = frame[target].to_numpy()
        for name in ("availability", "availability_plus_apx"):
            error = actual - frame[name].to_numpy()
            rows.append({"level": level, "model": name, "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error ** 2)), "n": len(frame)})
    dm_rows = []
    for level, frame, target, horizon in (("per_SP", pivot, lear.TARGET, 48), ("per_day", daily, "actual", 1)):
        actual = frame[target].to_numpy()
        result = lear.diebold_mariano(
            actual - frame["availability"].to_numpy(),
            actual - frame["availability_plus_apx"].to_numpy(),
            h=horizon,
        )
        dm_rows.append({
            "level": level,
            "comparison": "availability_vs_availability_plus_apx",
            "dm_statistic": result[0],
            "p_value": result[1],
            "mean_absolute_loss_difference": result[2],
            "n": len(frame),
            "newey_west_horizon": horizon,
        })
    metrics = pd.DataFrame(rows)
    dm = pd.DataFrame(dm_rows)
    predictions.to_parquet(PROC / "predictions_apx_availability_h48_full.parquet", index=False)
    metrics.to_csv(RESULTS / "65_apx_availability_h48_metrics.csv", index=False)
    dm.to_csv(RESULTS / "65_apx_availability_h48_dm.csv", index=False)
    pd.DataFrame([{
        "valid_delivery_dates": len(retained),
        "first_valid_date": retained.index.min().date().isoformat(),
        "last_valid_date": retained.index.max().date().isoformat(),
        "test_delivery_dates": len(test_dates),
        "price_feature": "apx_day_ahead_price",
        "excluded_day_rule": "retain only exact base/APX matches with 46 or 48 local settlement periods",
    }]).to_csv(RESULTS / "65_apx_availability_h48_sample.csv", index=False)
    print(metrics.to_string(index=False))
    print(dm.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (RESULTS / "65_apx_availability_h48_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
