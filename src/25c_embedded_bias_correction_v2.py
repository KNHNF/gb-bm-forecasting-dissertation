"""Evaluate rolling condition-varying bias correction for embedded wind."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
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


def condition_matrix(dates: pd.Series) -> np.ndarray:
    """Encode the pre-specified seasonal and weekly bias conditions."""
    dates = pd.to_datetime(dates)
    month_angle = 2 * np.pi * dates.dt.month.to_numpy() / 12
    weekdays = dates.dt.dayofweek.to_numpy()
    weekday_indicators = np.column_stack([(weekdays == day) for day in range(6)])
    return np.column_stack(
        [np.sin(month_angle), np.cos(month_angle), weekday_indicators]
    )


def build_data() -> pd.DataFrame:
    """Recreate script 25's daily table and attach realised daily wind."""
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
    return data


def evaluate(data: pd.DataFrame, daily_model) -> tuple[pd.DataFrame, np.ndarray]:
    """Run script 25's rolling design with a rolling error-regression arm."""
    baseline_columns = daily_model.FEATURE_COLUMNS
    embedded_columns = baseline_columns + [
        "embedded_wind_forecast_mean_mw",
        "embedded_solar_forecast_mean_mw",
    ]
    corrected_column = "embedded_wind_forecast_bias_corrected_mw"
    corrected_columns = baseline_columns + [
        corrected_column,
        "embedded_solar_forecast_mean_mw",
    ]
    rows = []
    corrections = []

    for _, row in data.iloc[-HOLDOUT_DAYS:].iterrows():
        train = data[data["date"] < row["date"]].tail(daily_model.CALIBRATION_ROWS).copy()
        bias_target = (
            train["embedded_wind_forecast_mean_mw"] - train["realised_wind_mean_mw"]
        ).to_numpy(dtype=float)
        bias_model = LinearRegression().fit(condition_matrix(train["date"]), bias_target)
        train[corrected_column] = (
            train["embedded_wind_forecast_mean_mw"]
            - bias_model.predict(condition_matrix(train["date"]))
        )
        corrected_test_wind = row["embedded_wind_forecast_mean_mw"] - bias_model.predict(
            condition_matrix(pd.Series([row["date"]]))
        )[0]
        corrections.append(row["embedded_wind_forecast_mean_mw"] - corrected_test_wind)

        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for model_name, columns, test_values in (
            ("baseline", baseline_columns, row[baseline_columns]),
            ("embedded", embedded_columns, row[embedded_columns]),
            (
                "embedded_bias_corrected",
                corrected_columns,
                pd.concat(
                    [
                        row[baseline_columns],
                        pd.Series(
                            {
                                corrected_column: corrected_test_wind,
                                "embedded_solar_forecast_mean_mw": row[
                                    "embedded_solar_forecast_mean_mw"
                                ],
                            }
                        ),
                    ]
                ),
            ),
        ):
            model = XGBRegressor(**daily_model.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), target)
            prediction = model.predict(test_values[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append(
                {
                    "date": row["date"],
                    "actual": row["neso_daily_cost_gbp"],
                    "model": model_name,
                    "prediction": prediction,
                }
            )
    return pd.DataFrame(rows), np.asarray(corrections)


def main() -> None:
    daily_model = load_module("19_neso_daily_models.py", "daily_model")
    lear = load_module("05_lear_baseline.py", "lear")
    predictions, corrections = evaluate(build_data(), daily_model)
    counts = predictions.groupby("model")["date"].nunique()
    if not (counts == HOLDOUT_DAYS).all():
        raise ValueError("Each arm must contain exactly the 332 script-25 holdout dates.")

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
    metrics.to_csv(RESULTS / "25c_embedded_bias_correction_v2_metrics.csv", index=False)

    pivot = predictions.pivot(index="date", columns="model", values=["actual", "prediction"])
    actual = pivot[("actual", "baseline")].to_numpy(dtype=float)
    comparisons = []
    for alternative in ("embedded", "embedded_bias_corrected"):
        baseline_errors = actual - pivot[("prediction", "baseline")].to_numpy(dtype=float)
        alternative_errors = actual - pivot[("prediction", alternative)].to_numpy(dtype=float)
        dm_statistic, p_value, loss_difference = lear.diebold_mariano(
            baseline_errors, alternative_errors, h=1
        )
        comparisons.append(
            {
                "comparison": f"baseline_vs_{alternative}",
                "dm_statistic": dm_statistic,
                "p_value": p_value,
                "mean_absolute_loss_difference_gbp_per_day": loss_difference,
                "n_days": len(actual),
                "newey_west_horizon": 1,
            }
        )
    pd.DataFrame(comparisons).to_csv(
        RESULTS / "25c_embedded_bias_correction_v2_dm.csv", index=False
    )

    embedded_predictions = pivot[("prediction", "embedded")].to_numpy(dtype=float)
    corrected_predictions = pivot[("prediction", "embedded_bias_corrected")].to_numpy(dtype=float)
    predictions_differ = not np.array_equal(embedded_predictions, corrected_predictions)
    prediction_difference_count = int(np.count_nonzero(embedded_predictions != corrected_predictions))
    correction_range = float(corrections.max() - corrections.min())
    correction_std = float(corrections.std(ddof=0))
    metric_lookup = metrics.set_index("model")
    dm_lookup = pd.DataFrame(comparisons).set_index("comparison")
    summary = (
        f"A rolling linear wind-error regression using seasonal sine/cosine terms and day-of-week "
        f"indicators was fitted on the preceding {daily_model.CALIBRATION_ROWS} rows for each "
        f"of the {HOLDOUT_DAYS} holdout dates. The date-specific predicted error correction ranged "
        f"from {corrections.min():,.1f} to {corrections.max():,.1f} MW (range {correction_range:,.1f} MW, "
        f"standard deviation {correction_std:,.1f} MW). Corrected predictions "
        f"{'differed' if predictions_differ else 'did not differ'} from the plain embedded predictions "
        f"on {prediction_difference_count} of {HOLDOUT_DAYS} dates. Baseline, embedded and corrected "
        f"MAE were GBP {metric_lookup.loc['baseline', 'mae_gbp_per_day']:,.0f}, GBP "
        f"{metric_lookup.loc['embedded', 'mae_gbp_per_day']:,.0f}, and GBP "
        f"{metric_lookup.loc['embedded_bias_corrected', 'mae_gbp_per_day']:,.0f} per day. The baseline "
        f"versus embedded and baseline versus corrected daily DM p-values were "
        f"{dm_lookup.loc['baseline_vs_embedded', 'p_value']:.4g} and "
        f"{dm_lookup.loc['baseline_vs_embedded_bias_corrected', 'p_value']:.4g}, respectively. "
        "Solar was not corrected because no same-day realised solar MW series exists in features.parquet."
    )
    (RESULTS / "25c_embedded_bias_correction_v2_summary.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
