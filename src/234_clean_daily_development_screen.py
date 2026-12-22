"""Run the frozen clean daily development screen, never a final holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
DOC = ROOT / "docs" / "234_clean_daily_development_protocol.md"
EXPECTED_PROTOCOL_SHA256 = "12327e31b943d1b4f1b010125707c810eec25eb5da2cc3a90e55a959fc51d9c1"
DEV_END = pd.Timestamp("2025-09-27")
EXPOSED_START = pd.Timestamp("2025-09-28")
PUB_LAG_DAYS = 15
REFIT_DAYS = 30
MIN_TRAIN_ROWS = 365
TARGET = "neso_daily_cost_gbp"
CALENDAR = ["day_of_week", "dow_sin", "dow_cos", "month_sin", "month_cos"]
CORE = CALENDAR + ["school_holiday_share", "wind_da_earliest_mw", "da_solar_mean_mw", "da_solar_peak_mw", "da_wind_dgws_mean_mw", "da_wind_dgws_peak_mw", "ndf_mean_mw", "ndf_peak_mw", "ndf_min_mw"]
WIDER = CORE + ["dc_dch_efa_sum", "dc_dcl_efa_sum", "dc_dch_efa_max", "dc_dcl_efa_max", "ic_trades_dm1_count", "ic_trades_dm1_buy_mw", "ic_trades_dm1_sell_mw", "sap_latest_p_kwh"]
BR = WIDER + ["br_pos_req_mean_mw", "br_pos_req_max_mw", "br_neg_req_mean_mw", "br_neg_req_max_mw"]
GROUPS = {
    "calendar": (CALENDAR, None),
    "core": (CORE, "is_core_complete"),
    "wider": (WIDER, "is_wider_complete"),
    "br": (BR, "is_br_complete"),
}
FORBIDDEN = ("cost_lag", "elexon_bm_cost", "disbsad", "ssp", "sbp", "niv", "system_price", "NOT_ASOF", "audit_")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_protocol() -> str:
    actual = sha256_file(DOC)
    if actual != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("Development protocol hash differs from the frozen specification")
    return actual


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame["date"].duplicated().any():
        raise ValueError("Development table has duplicate dates")
    if (frame["date"] >= EXPOSED_START).any():
        frame = frame.loc[frame["date"] <= DEV_END].copy()
    forbidden = [column for column in frame.columns if any(token.lower() in column.lower() for token in FORBIDDEN)]
    if forbidden:
        raise ValueError(f"Development table contains forbidden columns: {forbidden}")
    if frame["date"].max() > DEV_END:
        raise ValueError("Development table includes an exposed date")
    if TARGET not in frame:
        raise ValueError("Development table has no target")
    return frame.sort_values("date").reset_index(drop=True)


def eligible_rows(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    columns, flag = GROUPS[group]
    required = {"date", TARGET, *columns}
    if flag:
        required.add(flag)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{group} is missing columns: {sorted(missing)}")
    out = frame.dropna(subset=[TARGET, *columns]).copy()
    if flag:
        out = out.loc[out[flag]].copy()
    return out.sort_values("date").reset_index(drop=True)


def training_rows(rows: pd.DataFrame, block_start: pd.Timestamp) -> pd.DataFrame:
    boundary = block_start - pd.Timedelta(days=PUB_LAG_DAYS)
    train = rows.loc[rows["date"] <= boundary].copy()
    if not train.empty and train["date"].max() > boundary:
        raise AssertionError("Training label breaches the publication embargo")
    return train


def calendar_mean(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    means = train.groupby(["day_of_week", train["date"].dt.month])[TARGET].mean()
    fallback = float(train[TARGET].mean())
    return np.array([means.get((int(row.day_of_week), int(row.date.month)), fallback) for row in test.itertuples()], dtype=float)


def make_model(name: str):
    if name == "ridge":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-2, 4, 25)))])
    if name == "hist_gradient_boosting":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42))])
    raise ValueError(f"Unknown model: {name}")


def predict_group(rows: pd.DataFrame, group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns, _ = GROUPS[group]
    first_block = rows.loc[MIN_TRAIN_ROWS, "date"]
    blocks = pd.date_range(first_block, DEV_END, freq=f"{REFIT_DAYS}D")
    predictions, refits = [], []
    for block_start in blocks:
        test_end = min(block_start + pd.Timedelta(days=REFIT_DAYS - 1), DEV_END)
        train = training_rows(rows, block_start)
        test = rows.loc[rows["date"].between(block_start, test_end)].copy()
        if len(train) < MIN_TRAIN_ROWS or test.empty:
            continue
        arms = {"calendar_mean": calendar_mean(train, test)}
        for name in ("ridge", "hist_gradient_boosting"):
            model = make_model(name)
            model.fit(train[columns], train[TARGET])
            arms[name] = model.predict(test[columns])
        for arm, values in arms.items():
            predictions.append(pd.DataFrame({"date": test["date"], "actual_gbp": test[TARGET], "prediction_gbp": values, "group": group, "arm": arm, "block_start": block_start, "train_label_end": train["date"].max()}))
        refits.append({"group": group, "block_start": block_start, "test_end": test_end, "train_rows": len(train), "train_label_end": train["date"].max(), "test_rows": len(test), "features": ",".join(columns)})
    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), pd.DataFrame(refits)


def run(input_path: Path, output_dir: Path) -> dict:
    protocol_hash = verify_protocol()
    frame = validate_frame(pd.read_parquet(input_path))
    outputs = []
    logs = []
    for group in GROUPS:
        prediction, refit = predict_group(eligible_rows(frame, group), group)
        outputs.append(prediction)
        logs.append(refit)
    predictions = pd.concat(outputs, ignore_index=True)
    refits = pd.concat(logs, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "234_clean_daily_development_predictions.parquet"
    log_path = output_dir / "234_clean_daily_development_refit_log.csv"
    manifest_path = output_dir / "234_clean_daily_development_manifest.json"
    if any(path.exists() for path in (pred_path, log_path, manifest_path)):
        raise FileExistsError("Refusing to overwrite an existing clean development screen")
    predictions.to_parquet(pred_path, index=False)
    refits.to_csv(log_path, index=False)
    manifest = {"protocol_sha256": protocol_hash, "input_sha256": sha256_file(input_path), "development_end": str(DEV_END.date()), "publication_lag_days": PUB_LAG_DAYS, "refit_days": REFIT_DAYS, "prediction_rows": int(len(predictions)), "scope": "development only, not final evaluation"}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-development-only", action="store_true")
    parser.add_argument("--input", type=Path, default=PROC / "clean_daily_development_features.parquet")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if not args.confirm_development_only:
        raise SystemExit("Pass --confirm-development-only to run the frozen development screen")
    print(json.dumps(run(args.input, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
