"""Test embedded wind and solar only before the fixed official daily holdout."""

import importlib.util
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HOLDOUT_DAYS = 365
DEVELOPMENT_DAYS = 332


def load_daily_model_module():
    spec = importlib.util.spec_from_file_location(
        "daily_models", ROOT / "src" / "19_neso_daily_models.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_development_rows(base: pd.DataFrame, embedded: pd.DataFrame) -> pd.DataFrame:
    """Return matched rows ending strictly before the established daily holdout."""
    usable = base.loc[base["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    if len(usable) <= HOLDOUT_DAYS:
        raise ValueError("insufficient rows to define the existing daily holdout")
    holdout_start = usable.iloc[-HOLDOUT_DAYS]["date"]
    merged = usable.merge(
        embedded[["date", "embedded_wind_forecast_mean_mw", "embedded_solar_forecast_mean_mw"]],
        on="date",
        how="inner",
    ).dropna()
    development = merged.loc[merged["date"] < holdout_start].tail(DEVELOPMENT_DAYS).copy()
    if len(development) != DEVELOPMENT_DAYS:
        raise ValueError("insufficient matched development rows before official holdout")
    return development


def run() -> pd.DataFrame:
    model_module = load_daily_model_module()
    base = pd.read_parquet(PROC / "neso_daily_features.parquet")
    embedded = pd.read_parquet(PROC / "neso_embedded_wind_solar_ex_ante.parquet")
    development = select_development_rows(base, embedded)
    matched = base.loc[base["is_feature_complete"]].merge(
        embedded[["date", "embedded_wind_forecast_mean_mw", "embedded_solar_forecast_mean_mw"]],
        on="date",
        how="inner",
    ).dropna().sort_values("date")
    if matched["date"].duplicated().any():
        raise ValueError("duplicate matched dates")
    official_usable = base.loc[base["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    official_holdout_start = official_usable.iloc[-HOLDOUT_DAYS]["date"]
    if development["date"].max() >= official_holdout_start:
        raise ValueError("development rows overlap the fixed official holdout")
    embedded_columns = [
        *model_module.FEATURE_COLUMNS,
        "embedded_wind_forecast_mean_mw",
        "embedded_solar_forecast_mean_mw",
    ]
    rows = []
    for _, row in development.iterrows():
        train = matched.loc[matched["date"] < row["date"]].tail(model_module.CALIBRATION_ROWS)
        if len(train) < model_module.CALIBRATION_ROWS:
            raise ValueError("development test lacks a full rolling calibration window")
        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for name, columns in (("baseline", model_module.FEATURE_COLUMNS), ("embedded", embedded_columns)):
            model = XGBRegressor(**model_module.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), target)
            prediction = model.predict(row[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append({
                "date": row["date"],
                "actual_neso_daily_cost_gbp": row["neso_daily_cost_gbp"],
                "model": name,
                "prediction_gbp": prediction,
            })
    return pd.DataFrame(rows)


def score(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = load_daily_model_module()
    comparison = importlib.util.spec_from_file_location(
        "embedded_comparison", ROOT / "src" / "26_neso_embedded_sensitivity_comparison.py"
    )
    module = importlib.util.module_from_spec(comparison)
    comparison.loader.exec_module(module)
    wide = predictions.pivot(
        index=["date", "actual_neso_daily_cost_gbp"], columns="model", values="prediction_gbp"
    ).reset_index()
    metrics = pd.DataFrame([
        daily.evaluate(wide["actual_neso_daily_cost_gbp"].to_numpy(), wide["baseline"].to_numpy(), "baseline"),
        daily.evaluate(wide["actual_neso_daily_cost_gbp"].to_numpy(), wide["embedded"].to_numpy(), "embedded"),
    ])
    dm = module.compare(
        wide["actual_neso_daily_cost_gbp"].to_numpy(), wide["baseline"].to_numpy(), wide["embedded"].to_numpy()
    )
    return metrics, dm


def main() -> None:
    predictions = run()
    metrics, dm = score(predictions)
    predictions.to_parquet(PROC / "neso_embedded_development_sensitivity_predictions.parquet", index=False)
    metrics.to_csv(RESULTS / "134_neso_embedded_development_sensitivity_metrics.csv", index=False)
    dm.to_csv(RESULTS / "134_neso_embedded_development_sensitivity_comparison.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
    print(dm.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
