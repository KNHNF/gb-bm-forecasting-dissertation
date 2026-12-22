"""Score fixed clean-development predictions on matched delivery dates only."""

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "234_clean_daily_development_predictions.parquet"
METRICS = RESULTS / "235_clean_daily_development_metrics.csv"
DM = RESULTS / "235_clean_daily_development_dm.csv"
NW_LAG = 7
EXPOSED_START = pd.Timestamp("2025-09-28")


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def dm_absolute_error(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    differential = np.abs(reference) - np.abs(candidate)
    n = len(differential)
    if n < 2 or np.allclose(differential, differential[0]):
        return 0.0, 1.0
    centered = differential - differential.mean()
    variance = float(centered @ centered / n)
    for lag in range(1, min(NW_LAG, n - 1) + 1):
        weight = 1 - lag / (NW_LAG + 1)
        variance += float(2 * weight * (centered[lag:] @ centered[:-lag]) / n)
    statistic = float(differential.mean() / math.sqrt(variance / n)) if variance > 0 else 0.0
    return statistic, math.erfc(abs(statistic) / math.sqrt(2))


def align(predictions: pd.DataFrame, left_group: str, left_arm: str, right_group: str, right_arm: str) -> pd.DataFrame:
    left = predictions.loc[(predictions.group == left_group) & (predictions.arm == left_arm), ["date", "actual_gbp", "prediction_gbp"]].rename(columns={"actual_gbp": "actual_left", "prediction_gbp": "prediction_left"})
    right = predictions.loc[(predictions.group == right_group) & (predictions.arm == right_arm), ["date", "actual_gbp", "prediction_gbp"]].rename(columns={"actual_gbp": "actual_right", "prediction_gbp": "prediction_right"})
    both = left.merge(right, on="date", how="inner", validate="one_to_one")
    if both.empty or not np.allclose(both.actual_left, both.actual_right):
        raise ValueError("Prediction pair has no valid matched actuals")
    return both.rename(columns={"actual_left": "actual_gbp"})


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, arm), data in predictions.groupby(["group", "arm"]):
        error = data.actual_gbp - data.prediction_gbp
        rows.append({"group": group, "arm": arm, "n_days": len(data), "date_min": data.date.min().date().isoformat(), "date_max": data.date.max().date().isoformat(), "mae_gbp": error.abs().mean(), "rmse_gbp": float(np.sqrt(np.mean(error ** 2)))})
    return pd.DataFrame(rows)


def comparisons(predictions: pd.DataFrame) -> pd.DataFrame:
    specs = []
    for group in sorted(predictions.group.unique()):
        for arm in ["ridge", "hist_gradient_boosting"]:
            specs.append(("within_group", group, "calendar_mean", group, arm))
    for left, right in [("core", "wider"), ("wider", "br")]:
        for arm in ["calendar_mean", "ridge", "hist_gradient_boosting"]:
            specs.append(("source_addition", left, arm, right, arm))
    rows = []
    for family, reference_group, reference_arm, candidate_group, candidate_arm in specs:
        pair = align(predictions, reference_group, reference_arm, candidate_group, candidate_arm)
        reference_error = pair.actual_gbp - pair.prediction_left
        candidate_error = pair.actual_gbp - pair.prediction_right
        statistic, p_value = dm_absolute_error(reference_error.to_numpy(), candidate_error.to_numpy())
        rows.append({"family": family, "reference_group": reference_group, "reference_arm": reference_arm, "candidate_group": candidate_group, "candidate_arm": candidate_arm, "n_days": len(pair), "date_min": pair.date.min().date().isoformat(), "date_max": pair.date.max().date().isoformat(), "reference_mae_gbp": reference_error.abs().mean(), "candidate_mae_gbp": candidate_error.abs().mean(), "mae_change_pct": 100 * (candidate_error.abs().mean() / reference_error.abs().mean() - 1), "dm_stat_absolute_error": statistic, "p_value": p_value})
    result = pd.DataFrame(rows)
    result["p_holm"] = np.nan
    for family, index in result.groupby("family").groups.items():
        result.loc[index, "p_holm"] = holm(result.loc[index, "p_value"].tolist())
    return result


def main() -> None:
    if METRICS.exists() or DM.exists():
        raise FileExistsError("Refusing to overwrite existing comparison outputs")
    predictions = pd.read_parquet(PREDICTIONS)
    predictions["date"] = pd.to_datetime(predictions["date"])
    if (predictions.date >= EXPOSED_START).any():
        raise ValueError("Saved predictions contain exposed dates")
    metrics(predictions).to_csv(METRICS, index=False)
    comparisons(predictions).to_csv(DM, index=False)
    print(pd.read_csv(METRICS).round(2).to_string(index=False))
    print(pd.read_csv(DM).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
