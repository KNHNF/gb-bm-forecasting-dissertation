"""Evaluate a pre-holdout additive bias correction for embedded wind forecasts."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HOLDOUT_DAYS = 332


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_data() -> tuple[pd.DataFrame, bool]:
    """Build the script-25 daily table and attach realised daily wind."""
    base = pd.read_parquet(PROCESSED / "neso_daily_features.parquet")
    embedded = pd.read_parquet(PROCESSED / "neso_embedded_wind_solar_ex_ante.parquet")
    features = pd.read_parquet(PROCESSED / "features.parquet")

    original = base.merge(
        embedded[
            [
                "date",
                "embedded_wind_forecast_mean_mw",
                "embedded_solar_forecast_mean_mw",
            ]
        ],
        on="date",
        how="inner",
    ).dropna()

    features["date"] = pd.to_datetime(features["settlementDate"]).dt.normalize()
    realised_wind = (
        features.groupby("date", as_index=False)["wind_mw"]
        .mean()
        .rename(columns={"wind_mw": "realised_wind_mean_mw"})
    )
    data = original.merge(realised_wind, on="date", how="left")
    if data["realised_wind_mean_mw"].isna().any():
        raise ValueError("Realised wind is missing for one or more sensitivity dates.")
    if not np.array_equal(
        data.iloc[-HOLDOUT_DAYS:]["date"].to_numpy(),
        original.iloc[-HOLDOUT_DAYS:]["date"].to_numpy(),
    ):
        raise ValueError("Adding realised wind changed the script-25 holdout dates.")

    # There is only solar_pct, not a same-day realised solar MW counterpart.
    has_realised_solar_mw = "solar_mw" in features.columns
    return data, has_realised_solar_mw


def evaluate(data: pd.DataFrame, daily_model, bias_mw: float) -> pd.DataFrame:
    """Repeat script 25's expanding daily evaluation with three fixed arms."""
    baseline_columns = daily_model.FEATURE_COLUMNS
    embedded_columns = baseline_columns + [
        "embedded_wind_forecast_mean_mw",
        "embedded_solar_forecast_mean_mw",
    ]
    corrected_column = "embedded_wind_forecast_bias_corrected_mw"
    data = data.copy()
    data[corrected_column] = data["embedded_wind_forecast_mean_mw"] + bias_mw
    corrected_columns = baseline_columns + [
        corrected_column,
        "embedded_solar_forecast_mean_mw",
    ]

    rows = []
    holdout = data.iloc[-HOLDOUT_DAYS:]
    for _, row in holdout.iterrows():
        train = data[data["date"] < row["date"]].tail(daily_model.CALIBRATION_ROWS)
        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for model_name, columns in (
            ("baseline", baseline_columns),
            ("embedded", embedded_columns),
            ("embedded_bias_corrected", corrected_columns),
        ):
            model = XGBRegressor(**daily_model.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), target)
            prediction = model.predict(row[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append(
                {
                    "date": row["date"],
                    "actual": row["neso_daily_cost_gbp"],
                    "model": model_name,
                    "prediction": prediction,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    daily_model = load_module("19_neso_daily_models.py", "daily_model")
    lear = load_module("05_lear_baseline.py", "lear")
    data, has_realised_solar_mw = build_data()
    calibration = data.iloc[:-HOLDOUT_DAYS]

    # This single additive offset is estimated before the holdout and frozen.
    bias_mw = (
        calibration["realised_wind_mean_mw"]
        - calibration["embedded_wind_forecast_mean_mw"]
    ).mean()
    predictions = evaluate(data, daily_model, bias_mw)

    counts = predictions.groupby("model")["date"].nunique()
    if not (counts == HOLDOUT_DAYS).all():
        raise ValueError("Each arm must contain exactly the 332 script-25 holdout dates.")
    holdout_dates = predictions.groupby("model")["date"].apply(
        lambda dates: tuple(sorted(dates))
    )
    if holdout_dates.nunique() != 1:
        raise ValueError("The three arms do not use the same holdout dates.")

    metrics = (
        predictions.assign(
            absolute_error=lambda frame: (frame["actual"] - frame["prediction"]).abs(),
            squared_error=lambda frame: (frame["actual"] - frame["prediction"]) ** 2,
        )
        .groupby("model", as_index=False)
        .agg(
            mae_gbp_per_day=("absolute_error", "mean"),
            rmse_gbp_per_day=("squared_error", lambda values: float(np.sqrt(values.mean()))),
            n_days=("date", "nunique"),
        )
    )
    metrics.to_csv(RESULTS / "25b_embedded_bias_correction_metrics.csv", index=False)

    pivot = predictions.pivot(index="date", columns="model", values=["actual", "prediction"])
    actual = pivot[("actual", "baseline")].to_numpy(dtype=float)
    comparisons = []
    for alternative in ("embedded", "embedded_bias_corrected"):
        baseline_errors = actual - pivot[("prediction", "baseline")].to_numpy(dtype=float)
        alternative_errors = actual - pivot[("prediction", alternative)].to_numpy(dtype=float)
        dm_statistic, p_value, dm_loss_difference = lear.diebold_mariano(
            baseline_errors, alternative_errors, h=1
        )
        comparisons.append(
            {
                "comparison": f"baseline_vs_{alternative}",
                "dm_statistic": dm_statistic,
                "p_value": p_value,
                "mean_absolute_loss_difference_gbp_per_day": dm_loss_difference,
                "n_days": len(actual),
                "newey_west_horizon": 1,
            }
        )
    pd.DataFrame(comparisons).to_csv(
        RESULTS / "25b_embedded_bias_correction_dm.csv", index=False
    )

    metric_lookup = metrics.set_index("model")
    plain_mae = metric_lookup.loc["embedded", "mae_gbp_per_day"]
    corrected_mae = metric_lookup.loc["embedded_bias_corrected", "mae_gbp_per_day"]
    if corrected_mae < plain_mae:
        correction_effect = "improved"
    elif corrected_mae > plain_mae:
        correction_effect = "worsened"
    else:
        correction_effect = "did not change"
    dm_lookup = pd.DataFrame(comparisons).set_index("comparison")
    plain_p = dm_lookup.loc["baseline_vs_embedded", "p_value"]
    corrected_p = dm_lookup.loc["baseline_vs_embedded_bias_corrected", "p_value"]
    solar_note = (
        "Solar was not bias-corrected because features.parquet has solar_pct but no "
        "same-day realised solar MW series compatible with the embedded solar MW forecast."
        if not has_realised_solar_mw
        else "A same-day realised solar MW series was available."
    )
    summary = (
        f"The additive wind correction was estimated only on {len(calibration):,} pre-holdout "
        f"days and added {bias_mw:,.1f} MW to the embedded wind forecast. On the fixed "
        f"{HOLDOUT_DAYS}-day holdout, bias correction {correction_effect} the embedded model's "
        f"MAE from GBP {plain_mae:,.0f} to GBP {corrected_mae:,.0f} per day. The daily "
        f"Diebold-Mariano p-values for baseline versus embedded and baseline versus corrected "
        f"were {plain_p:.4g} and {corrected_p:.4g}, respectively; the accompanying DM table "
        f"reports the direction through baseline minus alternative absolute loss. {solar_note}"
    )
    (RESULTS / "25b_embedded_bias_correction_summary.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
