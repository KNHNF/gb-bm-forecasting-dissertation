import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
s = importlib.util.spec_from_file_location("s223", ROOT / "src" / "223_build_h48_sp_target.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)

def _raw(ds, n_sp, created="T23:15:00Z", extra=()):
    rows = []
    nxt = (pd.Timestamp(ds) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for sp in range(1, n_sp + 1):
        rows.append({"settlementDate": ds, "settlementPeriod": sp, "totalCashflow": 100.0, "createdDateTime": nxt + created, "kind": "ebocf_offer"})
        rows.append({"settlementDate": ds, "settlementPeriod": sp, "totalCashflow": -40.0, "createdDateTime": nxt + created, "kind": "ebocf_bid"})
        rows.append({"settlementDate": ds, "settlementPeriod": sp, "totalCashflow": 10.0, "volume": 1.0, "placeholder": False, "kind": "disbsad"})
    return pd.DataFrame(rows + list(extra))

def test_dst_days_have_46_and_50_periods():
    assert m.expected_sp("2024-03-31") == 46 and m.expected_sp("2024-10-27") == 50 and m.expected_sp("2024-07-01") == 48
    out = m.build(pd.concat([_raw("2024-03-31", 46), _raw("2024-10-27", 50)]))
    valid = out.loc[out["sp_valid"]].groupby("date").size()
    assert valid.loc[pd.Timestamp("2024-03-31")] == 46 and valid.loc[pd.Timestamp("2024-10-27")] == 50
    assert out.loc[~out["sp_valid"], m.TARGET_NAME].isna().all()

def test_placeholder_quarantined_and_daily_sum_reconciles():
    ph = {"settlementDate": "2022-12-12", "settlementPeriod": 5, "totalCashflow": 99_999.0 * 50, "volume": 50.0, "placeholder": True, "kind": "disbsad"}
    out = m.build(_raw("2022-12-12", 48, extra=[ph]))
    assert out[m.TARGET_NAME].sum() == 48 * 70.0 and out["disbsad_placeholder_cost_gbp"].sum() == 99_999.0 * 50
    raw207 = pd.DataFrame({"settlement_date": ["2022-12-12"], "ebocf_offer_gbp": [4800.0], "ebocf_bid_gbp": [-1920.0], "disbsad_cost_gbp": [480.0]})
    rec = m.reconcile(out, raw207)
    assert rec["abs_diff_gbp"].max() < 1.0
    assert m.is_placeholder(99_999.0 * 2, 2.0) and not m.is_placeholder(150.0, 2.0)

def test_late_vintage_quarantined_and_lag_rule_respects_d0():
    raw = _raw("2024-07-01", 48)
    raw.loc[(raw["settlementPeriod"] == 7) & (raw["kind"] == "ebocf_offer"), "createdDateTime"] = "2024-07-05T10:00:00Z"
    out = m.build(raw)
    v = out.loc[out["sp_valid"]]
    assert v["quarantined_late_vintage"].sum() == 1 and np.isnan(v.loc[v["settlementPeriod"] == 7, m.TARGET_NAME]).all()
    assert (out["available_at_utc"] < out["lag_input_cutoff_utc"]).all()
    assert out["rf_reconciliation_gbp"].isna().all() and out["target_label"].str.contains("not NESO").all()
