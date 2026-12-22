"""Development-only test of audited daily h=48 demand, margin and availability context."""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CALIBRATION_DAYS = 180
HOLDOUT_DAYS = 365
CONTEXT_COLUMNS = [
    "national_demand_mw",
    "margin_mw",
    "surplus_mw",
    "h48_context_availability_total_mw",
]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})


def load_daily_model_module():
    spec = importlib.util.spec_from_file_location("daily_models", ROOT / "src" / "19_neso_daily_models.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_lear_module():
    spec = importlib.util.spec_from_file_location("lear", ROOT / "src" / "05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def select_development_rows(base: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    base = base.copy()
    context = context.copy()
    base["date"] = pd.to_datetime(base["date"])
    context["delivery_date"] = pd.to_datetime(context["delivery_date"])
    context = context.rename(columns={"availability_total_mw": "h48_context_availability_total_mw"})
    official = base.loc[base["is_feature_complete"]].sort_values("date").reset_index(drop=True)
    holdout_start = official.iloc[-HOLDOUT_DAYS]["date"]
    matched = base.merge(context[["delivery_date", *CONTEXT_COLUMNS]], left_on="date", right_on="delivery_date", how="inner")
    required = [*load_daily_model_module().FEATURE_COLUMNS, *CONTEXT_COLUMNS, "neso_daily_cost_gbp"]
    matched = matched.dropna(subset=required).sort_values("date").reset_index(drop=True)
    development = matched.loc[matched["date"] < holdout_start].copy()
    if development["date"].duplicated().any():
        raise ValueError("context join produced duplicate dates")
    if len(development) <= CALIBRATION_DAYS:
        raise ValueError("insufficient matched development rows for rolling calibration")
    if development["date"].max() >= holdout_start:
        raise ValueError("development data overlaps the fixed daily holdout")
    return development


def plot_raw(data: pd.DataFrame) -> None:
    labels = [
        ("neso_daily_cost_gbp", "Published balancing cost (GBP)", "#5b6b7a"),
        ("national_demand_mw", "National demand forecast (MW)", "#1b9e77"),
        ("margin_mw", "Operating margin\nforecast (MW)", "#7570b3"),
        ("h48_context_availability_total_mw", "Available generation\nforecast (MW)", "#d95f02"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for axis, (column, label, colour) in zip(axes, labels):
        values = data.set_index("date")[column].reindex(pd.date_range("2024-01-01", "2024-12-31", freq="D"))
        axis.plot(values.index, values, color=colour, alpha=0.22, linewidth=0.7)
        axis.plot(values.index, values.rolling(14, min_periods=7).mean(), color=colour, linewidth=1.5)
        axis.set_ylabel(label)
    axes[0].set_title("Audited h=48 daily context, 2024 development data")
    axes[-1].set_xlabel("Delivery date")
    fig.subplots_adjust(left=0.19, hspace=0.32, top=0.93, bottom=0.08)
    fig.savefig(RESULTS / "153_daily_h48_context_raw_2024.png")
    plt.close(fig)


def run(data: pd.DataFrame) -> pd.DataFrame:
    daily = load_daily_model_module()
    feature_sets = {
        "baseline": daily.FEATURE_COLUMNS,
        "h48_context": [*daily.FEATURE_COLUMNS, *CONTEXT_COLUMNS],
    }
    rows = []
    for position in range(CALIBRATION_DAYS, len(data)):
        train = data.iloc[position - CALIBRATION_DAYS:position]
        test = data.iloc[position]
        target = train["neso_daily_cost_gbp"].to_numpy(dtype=float)
        for name, columns in feature_sets.items():
            model = XGBRegressor(**daily.XGB_PARAMS)
            model.fit(train[columns].to_numpy(dtype=float), target)
            prediction = model.predict(test[columns].to_numpy(dtype=float).reshape(1, -1))[0]
            rows.append({
                "date": test["date"], "actual": test["neso_daily_cost_gbp"],
                "model": name, "prediction": prediction,
            })
    return pd.DataFrame(rows)


def score(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    wide = predictions.pivot(index=["date", "actual"], columns="model", values="prediction").reset_index()
    daily = load_daily_model_module()
    metrics = pd.DataFrame([
        daily.evaluate(wide["actual"].to_numpy(), wide["baseline"].to_numpy(), "baseline"),
        daily.evaluate(wide["actual"].to_numpy(), wide["h48_context"].to_numpy(), "h48_context"),
    ])
    actual = wide["actual"].to_numpy()
    baseline = wide["baseline"].to_numpy()
    context = wide["h48_context"].to_numpy()
    dm, p_value, difference = load_lear_module().diebold_mariano(
        actual - context, actual - baseline, h=1
    )
    comparison = pd.DataFrame([{
        "comparison": "h48_context_vs_baseline",
        "n_days": len(actual),
        "baseline_mae_gbp": np.mean(np.abs(actual - baseline)),
        "h48_context_mae_gbp": np.mean(np.abs(actual - context)),
        "baseline_rmse_gbp": np.sqrt(np.mean((actual - baseline) ** 2)),
        "h48_context_rmse_gbp": np.sqrt(np.mean((actual - context) ** 2)),
        "dm_statistic": dm,
        "p_value": p_value,
        "mean_absolute_loss_difference_gbp": difference,
        "better_by_absolute_loss": "h48_context" if difference < 0 else "baseline",
        "statistically_significant_at_5pct": p_value < 0.05,
    }])
    return metrics, comparison


def main() -> None:
    base = pd.read_parquet(PROC / "neso_daily_features.parquet")
    context = pd.read_parquet(PROC / "daily_h48_context_development_2024.parquet")
    context["delivery_date"] = pd.to_datetime(context["delivery_date"])
    raw = base[["date", "neso_daily_cost_gbp"]].merge(
        context.rename(columns={"delivery_date": "date", "availability_total_mw": "h48_context_availability_total_mw"})[
            ["date", "national_demand_mw", "margin_mw", "h48_context_availability_total_mw"]
        ], on="date", how="inner"
    )
    plot_raw(raw)
    development = select_development_rows(base, context)
    predictions = run(development)
    metrics, comparison = score(predictions)
    predictions.to_parquet(PROC / "153_daily_h48_context_development_predictions.parquet", index=False)
    metrics.to_csv(RESULTS / "153_daily_h48_context_development_metrics.csv", index=False)
    comparison.to_csv(RESULTS / "153_daily_h48_context_development_comparison.csv", index=False)
    print(f"development rows: {len(development)}, rolling evaluation days: {len(predictions) // 2}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.6g}"))


if __name__ == "__main__":
    main()
