"""
Loads the XGBoost day-ahead (h=48) forecaster used by the FastAPI service.

LIMITATION (documented, not hidden): none of scripts 05/06/07 persist a
fitted model object to disk. Each rolling-window evaluation run fits a
fresh XGBRegressor per test day and discards it once that day's SPs are
scored (see run_xgb() in ../src/06_xgboost_model.py). There is therefore no
saved .joblib/.pkl artefact to load here.

This module does not duplicate that modelling logic. It imports
06_xgboost_model.py exactly the way 06 itself imports 05 (importlib, since
the filenames start with a digit) and reuses its XGB_PARAMS and the shared
admissible_features() from 05, then fits ONE XGBRegressor at service
startup on the most recent CALIB_DAYS window of features.parquet (the same
window width script 06 uses for every rolling fit). That single model is
cached in memory and reused for every /forecast request; requests do not
each trigger a refit.

Because this is the day-ahead (h=48) task, admissible features for a given
target date are already the lag>=48 / calendar columns baked into
features.parquet, so a request only needs a settlementDate that has a row
in the existing feature table (i.e. no live BMRS call happens here).
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd

SERVICE_DIR = Path(__file__).parent
ROOT = SERVICE_DIR.parent
SRC = ROOT / "src"
PROC = ROOT / "data" / "processed"

# 05_lear_baseline.py does `import mlflow_utils` as a bare module, which
# only resolves when src/ is on sys.path (true when it's run directly as
# a script). Add it here so the same file loads correctly when imported
# from this service instead.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HORIZON = 48  # day-ahead, the dissertation's headline task


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Forecaster:
    """Fit-once, predict-many wrapper around script 06's XGBoost logic."""

    def __init__(self):
        self.lear = _load_module("lear_baseline", "05_lear_baseline.py")
        self.xgb_mod = _load_module("xgb_model", "06_xgboost_model.py")

        self.df = pd.read_parquet(PROC / "features.parquet")
        self.df["settlementDate"] = pd.to_datetime(self.df["settlementDate"])
        self.features = self.lear.admissible_features(self.df, HORIZON)
        self.target = self.lear.TARGET
        self.calib_days = self.lear.CALIB_DAYS
        self.min_date = self.df["settlementDate"].min()
        self.max_date = self.df["settlementDate"].max()

        train_end = self.max_date
        train_start = train_end - pd.Timedelta(days=self.calib_days)
        train = self.df[(self.df["settlementDate"] >= train_start)
                         & (self.df["settlementDate"] <= train_end)]

        from xgboost import XGBRegressor
        self.model = XGBRegressor(**self.xgb_mod.XGB_PARAMS)
        self.model.fit(train[self.features].to_numpy(), train[self.target].to_numpy())

        self.n_train_rows = len(train)
        self.train_start = train_start
        self.train_end = train_end
        self.model_version = self._compute_version()

    def _compute_version(self) -> str:
        """Deterministic tag: model family + horizon + training window +
        a short hash of the hyperparameters, so a client can tell whether
        two service instances are running the same configuration."""
        params_str = repr(sorted(self.xgb_mod.XGB_PARAMS.items()))
        h = hashlib.sha256(params_str.encode()).hexdigest()[:8]
        return (f"xgb-h{HORIZON}-calib{self.calib_days}d"
                f"-trained{self.train_end.date()}-{h}")

    def available_range(self):
        return self.min_date.date().isoformat(), self.max_date.date().isoformat()

    def predict_day(self, date_str: str) -> pd.DataFrame:
        target_date = pd.to_datetime(date_str)
        day = self.df[self.df["settlementDate"] == target_date]
        if day.empty:
            raise ValueError(
                f"No feature row for {date_str}. Available range is "
                f"{self.min_date.date()} to {self.max_date.date()}."
            )
        X = day[self.features].to_numpy()
        y_hat = self.model.predict(X)
        out = day[["settlementDate", "settlementPeriod", self.target]].copy()
        out["pred_xgb"] = y_hat
        out["settlementDate"] = out["settlementDate"].dt.strftime("%Y-%m-%d")
        return out.rename(columns={self.target: "actual_approx_cost_gbp"})
