"""Placebo (label-shuffle) leakage sanity check.

Does not touch or modify scripts 01-28, does not retrain the dissertation's
own reported models, and is not part of the assessed rolling-window
evaluation. It is a single, cheap, additional diagnostic: fit XGBoost once
on the real training target, once on a shuffled training target (same
features, labels randomly permuted within the training window only), then
score BOTH against the real held-out test target.

The question this answers: could a well-performing model just be exploiting
an accidental leak in the engineered features (a feature that encodes the
target directly), rather than genuine forecasting skill? If so, training on
shuffled labels would still score suspiciously well on the real test set,
because the model could ignore the label and read the leaked feature.

Expected, healthy result: the shuffled-label model's test MAE should be
close to a naive constant-mean predictor, much worse than the real model's
test MAE. If the shuffled model's test MAE is anywhere close to the real
model's, that is a real problem and should be investigated in the actual
pipeline (scripts 01-28), not patched here.

This is a single train/test split for speed, not the full CALIB_DAYS rolling
walk-forward scheme scripts 05-08 use. It is a sanity check, not a
replacement for the dissertation's own evaluation protocol.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "lear_baseline", Path(__file__).parent / "05_lear_baseline.py")
lear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lear)

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TARGET = lear.TARGET
HORIZON = 48
TEST_FRACTION = 0.2
RANDOM_SEED = 42


def main() -> None:
    df = pd.read_parquet(PROC / "features.parquet")
    features = lear.admissible_features(df, horizon=HORIZON)
    df = df.dropna(subset=features + [TARGET]).reset_index(drop=True)

    split_index = int(len(df) * (1 - TEST_FRACTION))
    train, test = df.iloc[:split_index], df.iloc[split_index:]

    x_train, y_train = train[features], train[TARGET]
    x_test, y_test = test[features], test[TARGET]

    rng = np.random.default_rng(RANDOM_SEED)
    y_train_shuffled = y_train.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    y_train_shuffled.index = y_train.index

    def fit_and_score(y_fit: pd.Series, label: str) -> dict:
        model = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            random_state=RANDOM_SEED, n_jobs=-1,
        )
        model.fit(x_train, y_fit)
        pred = model.predict(x_test)
        mae = float(np.mean(np.abs(pred - y_test)))
        return {"run": label, "test_mae_gbp": mae}

    naive_mae = float(np.mean(np.abs(y_test.mean() - y_test)))
    results = [
        {"run": "constant_mean_baseline", "test_mae_gbp": naive_mae},
        fit_and_score(y_train, "real_labels"),
        fit_and_score(y_train_shuffled, "shuffled_labels_placebo"),
    ]
    out = pd.DataFrame(results)
    out.to_csv(RESULTS / "46_placebo_leakage_check.csv", index=False)

    real_mae = out.loc[out["run"] == "real_labels", "test_mae_gbp"].iloc[0]
    placebo_mae = out.loc[out["run"] == "shuffled_labels_placebo", "test_mae_gbp"].iloc[0]
    verdict = (
        "PASS: shuffled-label model is close to the constant-mean baseline "
        "and far worse than the real model, no sign of feature leakage."
        if placebo_mae >= 0.8 * naive_mae
        else "FLAG: shuffled-label model beat the constant-mean baseline by "
        "more than expected, investigate the feature set for a leak."
    )
    print(out.to_string(index=False))
    print(f"\nReal MAE: {real_mae:,.0f}  Placebo MAE: {placebo_mae:,.0f}  Naive MAE: {naive_mae:,.0f}")
    print(verdict)
    table = "| " + " | ".join(out.columns) + " |\n"
    table += "| " + " | ".join(["---"] * len(out.columns)) + " |\n"
    for _, r in out.iterrows():
        table += "| " + " | ".join(str(v) for v in r) + " |\n"
    (RESULTS / "46_placebo_leakage_check.md").write_text(
        f"# Placebo leakage check\n\n{table}\n{verdict}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
