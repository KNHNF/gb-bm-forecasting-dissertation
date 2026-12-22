"""Read-only check: recompute the frozen 14 December 2026 scores from the saved forecasts and outcomes."""
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
score = json.loads((HERE / "277_protocol261_score_dissertation_look.json").read_text())
outcomes_path = HERE / "outcomes_35_14dec2026.csv"
assert hashlib.sha256(outcomes_path.read_bytes()).hexdigest() == score["outcomes_sha256"], "outcomes hash differs"
out = pd.read_csv(outcomes_path).set_index("delivery_date")["official_neso_daily_cost_gbp"]

rows = []
for date in out.index:
    f = json.loads((HERE / f"forecasts/244_prospective_clean_forecast_{date}.json").read_text())
    b = json.loads((HERE / f"forecasts/271_prospective_baselines_{date}.json").read_text())
    row = {"ridge": f["models"]["ridge"], "hgb": f["models"]["hist_gradient_boosting"]}
    row.update({k: v["value"] for k, v in b["arms"].items()})
    rows.append(pd.Series(row, name=date))
err = pd.DataFrame(rows).sub(out, axis=0)

failures = 0
for arm, saved in score["results"]["secondary"]["arms"].items():
    mae, bias = err[arm].abs().mean(), err[arm].mean()
    ok = abs(mae - saved["mae"]) < 1 and abs(bias - saved["bias"]) < 1
    failures += not ok
    print(f"{arm:6s} MAE {mae / 1e6:8.3f}m  saved {saved['mae'] / 1e6:8.3f}m  {'OK' if ok else 'MISMATCH'}")
print(f"n={len(out)} dates; {'all arms reproduce' if not failures else f'{failures} mismatches'}")
raise SystemExit(failures)
