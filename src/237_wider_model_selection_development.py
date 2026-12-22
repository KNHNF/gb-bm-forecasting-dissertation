"""Compare retained daily models on fixed, clean wider-group predictions."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "234_clean_daily_development_predictions.parquet"
PROTOCOL = ROOT / "docs" / "237_wider_model_selection_development_protocol.md"
PROTOCOL_SHA256 = "b19274b19f028df64a1549bed3ae37db2bd58416429ec91688ef3fa7a4f1ea96"
OUTPUT = RESULTS / "237_wider_model_selection_development.csv"
MANIFEST = RESULTS / "237_wider_model_selection_development_manifest.json"
EXPOSED_START = pd.Timestamp("2025-09-28")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dm_function():
    spec = importlib.util.spec_from_file_location("comparison", ROOT / "src" / "235_clean_daily_development_comparison.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dm_absolute_error


def wider_pair(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = predictions.loc[
        (predictions["group"] == "wider")
        & (predictions["arm"].isin(["ridge", "hist_gradient_boosting"])),
        ["date", "arm", "actual_gbp", "prediction_gbp"],
    ].copy()
    if len(rows) % 2 or not rows.groupby(["date", "arm"]).size().eq(1).all():
        raise ValueError("Wider predictions must contain one row per model and date")
    wide = rows.pivot(index="date", columns="arm", values=["actual_gbp", "prediction_gbp"])
    if wide.isna().any().any() or not np.allclose(wide["actual_gbp"]["ridge"], wide["actual_gbp"]["hist_gradient_boosting"]):
        raise ValueError("Wider model predictions have mismatched dates or actual values")
    return pd.DataFrame({
        "date": wide.index,
        "actual_gbp": wide["actual_gbp"]["ridge"].to_numpy(),
        "ridge_prediction_gbp": wide["prediction_gbp"]["ridge"].to_numpy(),
        "hgb_prediction_gbp": wide["prediction_gbp"]["hist_gradient_boosting"].to_numpy(),
    })


def compare(pair: pd.DataFrame) -> dict:
    ridge_error = pair["actual_gbp"] - pair["ridge_prediction_gbp"]
    hgb_error = pair["actual_gbp"] - pair["hgb_prediction_gbp"]
    statistic, p_value = load_dm_function()(ridge_error.to_numpy(), hgb_error.to_numpy())
    ridge_mae = float(ridge_error.abs().mean())
    hgb_mae = float(hgb_error.abs().mean())
    return {
        "n_days": len(pair),
        "date_min": pair["date"].min().date().isoformat(),
        "date_max": pair["date"].max().date().isoformat(),
        "ridge_mae_gbp": ridge_mae,
        "hist_gradient_boosting_mae_gbp": hgb_mae,
        "hgb_vs_ridge_mae_change_pct": 100 * (hgb_mae / ridge_mae - 1) if ridge_mae else float("nan"),
        "dm_stat_absolute_error": statistic,
        "p_value": p_value,
        "provisional_candidate": "hist_gradient_boosting" if hgb_mae < ridge_mae and p_value < 0.05 else "retain_both",
    }


def main() -> None:
    if OUTPUT.exists() or MANIFEST.exists():
        raise FileExistsError("Refusing to overwrite a fixed model-selection result")
    if sha256(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("Frozen model-selection protocol hash does not match")
    predictions = pd.read_parquet(PREDICTIONS)
    predictions["date"] = pd.to_datetime(predictions["date"])
    if (predictions["date"] >= EXPOSED_START).any():
        raise ValueError("Saved predictions contain exposed dates")
    result = compare(wider_pair(predictions))
    pd.DataFrame([result]).to_csv(OUTPUT, index=False)
    MANIFEST.write_text(json.dumps({"protocol_sha256": PROTOCOL_SHA256, "predictions_sha256": sha256(PREDICTIONS), "scope": "development only, not final evaluation"}, indent=2), encoding="utf-8")
    print(pd.DataFrame([result]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
