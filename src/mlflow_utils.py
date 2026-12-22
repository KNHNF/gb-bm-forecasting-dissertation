"""
Shared MLflow tracking helpers for scripts 05 (LEAR), 06 (XGBoost) and
07 (LSTM).

Pure tracking wrapper: no modelling logic lives here. One local file-store
experiment ("gb-bm-forecasting") so all three model families land in the
same MLflow UI view and are comparable by params/metrics/tags. Tracking is
best-effort: if mlflow is not installed, or a run fails to start, the
calling script must still produce its CSV/parquet outputs, so tracking
failures are logged and swallowed rather than raised.

Inputs:  none (wraps existing evaluate() output already computed by 05).
Outputs: mlruns/ at the repo root (gitignored, local-only).
"""

import os
import warnings
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
MLRUNS_DIR = ROOT / "mlruns"
EXPERIMENT_NAME = "gb-bm-forecasting"

# mlflow >=3 deprecates the plain filesystem store in favour of a database
# backend. This project deliberately wants a local mlruns/ directory (no
# server, no sqlite file to manage for a one-person dissertation artefact),
# so opt back in explicitly rather than silently hitting the exception.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

try:
    import mlflow
    _HAVE_MLFLOW = True
except ImportError:
    _HAVE_MLFLOW = False


def _init():
    if not _HAVE_MLFLOW:
        return False
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    return True


@contextmanager
def tracked_run(model_name: str, params: dict, tags: dict | None = None):
    """Context manager wrapping one training/eval run.

    Usage:
        with tracked_run("lear", {"horizon": 48, "calib_days": 730}) as run:
            ... existing script logic unchanged ...
            log_eval_results(metrics, dm_df)
            log_output_files([pred_path, met_path])

    If mlflow is unavailable or set-up fails, yields None and every logging
    call below becomes a no-op, so scripts run identically without mlflow
    installed.
    """
    if not _init():
        warnings.warn("mlflow not available, skipping run tracking")
        yield None
        return
    run_name = f"{model_name}_h{params.get('horizon', '?')}"
    try:
        run_context = mlflow.start_run(run_name=run_name, tags=tags)
    except Exception as exc:  # tracking must never break a training run
        warnings.warn(f"mlflow run failed, continuing without tracking: {exc}")
        yield None
        return
    with run_context as run:
        try:
            mlflow.set_tag("model_family", model_name)
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
        except Exception as exc:
            warnings.warn(f"mlflow setup failed, continuing without tracking: {exc}")
        yield run


def log_eval_results(metrics_df: pd.DataFrame, dm_df: pd.DataFrame | None = None):
    """Log the metrics/DM DataFrames returned by 05_lear_baseline.evaluate().

    metrics_df has columns [level, model, MAE, RMSE, rMAE_vs_naive_lag48,
    ...]; each (level, model) pair becomes a metric key prefix, e.g.
    per_SP_lear_MAE, per_day_lear_rMAE_vs_naive_lag48. dm_df (optional, see
    evaluate()'s dm_results return) logs DM statistic/p-value/effect size
    per benchmark comparison.
    """
    if not _HAVE_MLFLOW or mlflow.active_run() is None:
        return
    try:
        for _, row in metrics_df.iterrows():
            prefix = f"{row['level']}_{row['model']}"
            for col in metrics_df.columns:
                if col in ("level", "model"):
                    continue
                val = row[col]
                if pd.notna(val):
                    mlflow.log_metric(f"{prefix}_{col}", float(val))

        if dm_df is not None:
            for _, row in dm_df.iterrows():
                bench = row["benchmark"]
                mlflow.log_metric(f"dm_{bench}_statistic", float(row["dm_statistic"]))
                mlflow.log_metric(f"dm_{bench}_pvalue", float(row["p_value"]))
                mlflow.log_metric(f"dm_{bench}_mean_loss_diff", float(row["mean_loss_diff"]))
    except Exception as exc:
        warnings.warn(f"mlflow metric logging failed: {exc}")


def log_output_files(paths):
    """Attach existing output files (predictions parquet, metrics csv) as
    run artifacts. Copies whatever already exists on disk, does not
    regenerate anything."""
    if not _HAVE_MLFLOW or mlflow.active_run() is None:
        return
    try:
        for p in paths:
            p = Path(p)
            if p.exists():
                mlflow.log_artifact(str(p))
    except Exception as exc:
        warnings.warn(f"mlflow artifact logging failed: {exc}")
