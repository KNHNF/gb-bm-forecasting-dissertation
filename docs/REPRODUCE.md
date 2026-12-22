# Reproduce saved development scores and figures

Run from a clean checkout of this repository. Python 3.11 is used by CI.

```powershell
git clone https://github.com/KNHNF/gb-bm-forecasting-dissertation.git
cd gb-bm-forecasting-dissertation
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r dev-requirements.txt
.\.venv\Scripts\python.exe scripts/check_feature_leakage.py
.\.venv\Scripts\python.exe scripts/score_saved_predictions.py
.\.venv\Scripts\python.exe scripts/plot_saved_predictions.py
.\.venv\Scripts\python.exe -m pytest tests/test_feature_leakage_diff.py -q
```

On Linux or macOS, use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

Inputs: `results/265_nested_predictions.parquet`, `results/263_dev_baseline_predictions.parquet`.

Outputs: `results/score_saved_predictions.json`, `results/reproduced_figures/development_predictions.png`, `results/reproduced_figures/development_mae.png`.

The prospective sample needs separately captured daily evidence and published outcomes. Reproducing its final figures from a clean checkout is UNVERIFIED as of 2026-11-08.
