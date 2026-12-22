import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
s = importlib.util.spec_from_file_location("s221", ROOT / "src" / "221_audit_dgws_revisions.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)

def _issue(q, pub, rev=1):
    return [{"settlementPeriod": sp, "psrType": "Solar", "quantity": q, "publishTime": pub, "processType": "Day ahead", "documentRevisionNumber": rev} for sp in range(1, 49)]

def test_detects_stored_values_from_post_cutoff_revision():
    day = pd.Timestamp("2024-07-01")  # cut-off 2024-06-30T23:00Z
    issues = pd.DataFrame(_issue(100.0, "2024-06-30T16:45:00Z") + _issue(250.0, "2024-07-01T09:00:00Z", 2))
    leaky = pd.DataFrame(_issue(250.0, "2024-06-30T16:45:00Z"))  # value overwritten, publishTime kept
    r = m.compare(issues, leaky, day)
    assert r["rows_stored_ne_asof_latest"] == 48 and r["rows_stored_equal_post_cutoff_issue"] == 48 and r["da_issues_after_cutoff"] == 1
    clean = pd.DataFrame(_issue(100.0, "2024-06-30T16:45:00Z"))
    r = m.compare(issues, clean, day)
    assert r["rows_stored_ne_asof_latest"] == 0

def test_sample_is_stratified():
    d = m.sample_days()
    assert 40 <= len(d) <= 60 and len({x.year for x in d}) >= 8 and len({x.month for x in d}) >= 6
