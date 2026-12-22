"""Rerun the src/130 validation stage on features_aligned.parquet, with the old file as a control.

The final stage is not run: its dates pass the development end of 27 September 2025.
"""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
DEVELOPMENT_END = pd.Timestamp("2025-09-27")
STEM = "130_wind_spike_warning_h48_validation_full"

spec = importlib.util.spec_from_file_location("m130", ROOT / "src" / "130_wind_spike_warning_h48.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
read_parquet = pd.read_parquet


def run(features_file: str):
    def redirect(path, *args, **kwargs):
        if Path(path).name == "features.parquet":
            path = Path(path).with_name(features_file)
        return read_parquet(path, *args, **kwargs)

    pd.read_parquet = redirect
    try:
        metrics, labelled = m.evaluate(m.run("validation", None))
    finally:
        pd.read_parquet = read_parquet
    if pd.to_datetime(labelled.settlementDate).max() > DEVELOPMENT_END:
        raise ValueError("Test dates pass the development end")
    return metrics, labelled


if __name__ == "__main__":
    out_metrics = RESULTS / f"{STEM}_aligned_metrics.csv"
    out_predictions = RESULTS / f"{STEM}_aligned_predictions.csv"
    if out_metrics.exists() or out_predictions.exists():
        raise FileExistsError("Refusing to overwrite an aligned result")
    control, control_rows = run("features.parquet")
    aligned, aligned_rows = run("features_aligned.parquet")
    aligned.to_csv(out_metrics, index=False)
    aligned_rows.to_csv(out_predictions, index=False)
    saved = pd.read_csv(RESULTS / f"{STEM}_metrics.csv")
    table = pd.concat({"saved": saved.T, "control": control.T, "aligned": aligned.T}, axis=1)
    print(table.to_string())
    for name, frame in (("control", control_rows), ("aligned", aligned_rows)):
        print(name, frame.settlementDate.min(), frame.settlementDate.max(), frame.settlementDate.nunique())
