import importlib.util
from pathlib import Path

import pandas as pd

_s = importlib.util.spec_from_file_location("fresh", Path(__file__).parent.parent / "src" / "291_fresh_label_sensitivity.py")
fresh = importlib.util.module_from_spec(_s); _s.loader.exec_module(fresh)


def test_label_needs_age_and_publication_before_issue():
    outcomes = pd.DataFrame({"outcome_published_at_utc": ["2026-10-25T11:00:00+00:00", "2026-11-05T00:00:00+00:00",
                                                          "2026-10-31T15:00:00+00:00"]},
                            index=["2026-10-20", "2026-10-21", "2026-10-22"])
    used = fresh.eligible(outcomes, "2026-11-05", "2026-11-04T23:49:00+00:00")
    assert list(used.index) == ["2026-10-20"]
