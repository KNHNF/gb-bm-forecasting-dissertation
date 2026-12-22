"""Conformal / quantile intervals: future-work scaffold (no full retrain).

Documents how split-conformal and conformalised quantile regression (CQR)
could be layered on existing XGBoost daily-aggregate predictions from script
06. Runs a tiny smoke on the last 90 test days only if predictions exist.

Outputs: results/11b_conformal_smoke.csv (when smoke runs)
          prints a markdown block suitable for Methods / Future Work.

This is NOT part of the headline evaluation harness; it is an extension path.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location(
    "lear_baseline", Path(__file__).parent / "05_lear_baseline.py")
lear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lear)
TARGET = lear.TARGET


FUTURE_WORK_MD = """
## Future work: uncertainty on daily aggregate BM cost

**Goal:** attach calibrated prediction intervals to the novelty target
(daily aggregate GBP), using existing point forecasts from XGBoost without
retraining the rolling h=48 SP model.

### Split conformal (daily level)

1. Build daily actuals and XGB predictions by summing SP rows per
   `settlementDate` (same as `evaluate()` in script 05).
2. Hold out the last *m* test days as a calibration set (e.g. m=90).
3. Nonconformity scores: `s_i = |y_i - y_hat_i|` on the calibration days.
4. For a new day, interval `[y_hat - q, y_hat + q]` where `q` is the
   `(1-a)(1 + 1/m)` quantile of `{s_i}` (split conformal, finite-sample
   correction). Coverage approx `1-a` under exchangeability.

```python
# pseudocode — daily aggregate, split conformal
daily = preds.groupby("settlementDate").agg(
    actual=(TARGET, "sum"), pred=("pred_xgb", "sum"))
cal, test = daily.iloc[-m-cal_size:-m], daily.iloc[-m:]
scores = np.abs(cal["actual"] - cal["pred"])
q = np.quantile(scores, np.ceil((1 - alpha) * (len(cal) + 1)) / len(cal))
test["lo"], test["hi"] = test["pred"] - q, test["pred"] + q
coverage = ((test["actual"] >= test["lo"]) & (test["actual"] <= test["hi"])).mean()
```

### Conformalised quantile regression (CQR)

Train (or reuse) lower/upper quantile models at daily level — e.g. XGBoost
`objective='reg:quantileerror'` with `quantile_alpha=0.05/0.95` on the same
rolling scheme, **or** post-process SP quantile forecasts then sum to daily.
Calibrate with conformal scores `max(q_lo - y, y - q_hi, 0)` on a held-out
calibration slice (Romano et al. 2019). CQR typically yields sharper intervals
than symmetric split conformal when the error distribution is skewed (BM cost
spikes).

### Practical notes for this dissertation

- Report intervals on **daily aggregate** only; SP-level conformal on 48
  correlated sums needs grouped conformal or day-level scores.
- Use the common sample dates from script 08 so intervals align with reported
  metrics.
- Compare interval width and coverage on spike days (top decile daily actual)
  vs normal days — expect under-coverage if the calibration window excludes
  recent regime shifts (same non-stationarity seen in the calib sweep).
- References: Nowotarski & Weron (2018) survey; Messer et al. (2020) CP for
  power markets; Romano et al. (2019) CQR; recent arXiv:2502.04935 on CP in
  balancing markets.

### Scope decision (Aug 2026)

Full CQR retrain is **out of scope** for the Jan 2027 submission. The headline
artefact stays point forecasts + regime analysis (script 11). A 90-day smoke
below demonstrates feasibility for the Future Work section.
"""


def smoke_split_conformal(m_cal: int = 180, m_test: int = 90,
                          alpha: float = 0.1) -> pd.DataFrame | None:
    """Tiny split-conformal smoke on daily XGB h=48 predictions."""
    path = PROC / "predictions_xgb_h48.parquet"
    if not path.exists():
        print(f"skip smoke: {path} not found")
        return None

    preds = pd.read_parquet(path).dropna(subset=[TARGET, "pred_xgb"])
    daily = preds.groupby("settlementDate").agg(
        actual=(TARGET, "sum"), pred=("pred_xgb", "sum")).reset_index()
    daily = daily.sort_values("settlementDate")
    need = m_cal + m_test
    if len(daily) < need:
        print(f"skip smoke: only {len(daily)} daily rows, need {need}")
        return None

    cal = daily.iloc[-need:-m_test]
    test = daily.iloc[-m_test:]
    scores = np.abs(cal["actual"] - cal["pred"])
    q_level = np.ceil((1 - alpha) * (len(cal) + 1)) / len(cal)
    q = float(np.quantile(scores, min(q_level, 1.0)))

    out = test.copy()
    out["lo"] = out["pred"] - q
    out["hi"] = out["pred"] + q
    out["covered"] = (out["actual"] >= out["lo"]) & (out["actual"] <= out["hi"])
    out["alpha"] = alpha
    out["q_abs"] = q

    coverage = out["covered"].mean()
    width = (2 * q)
    print(f"\n--- Split-conformal smoke (daily XGB, alpha={alpha}) ---")
    print(f"  calibration days: {len(cal)}, test days: {len(test)}")
    print(f"  symmetric half-width: GBP {q:,.0f}/day")
    print(f"  empirical coverage: {coverage:.1%} (target {1-alpha:.0%})")
    print(f"  mean daily |error|: GBP {np.abs(out['actual'] - out['pred']).mean():,.0f}")

    return out


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(FUTURE_WORK_MD)
    out = smoke_split_conformal()
    if out is not None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / "11b_conformal_smoke.csv"
        out.to_csv(path, index=False)
        print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
