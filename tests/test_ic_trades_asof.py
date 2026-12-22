import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("ic", ROOT / "src" / "199_fetch_ic_trades.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _raw():
    return pd.DataFrame({
        "Published DateTime": ["2025-07-01T17:15:00", "2025-07-02T22:30:00", "2025-07-02T10:00:00"],
        "Start Time": ["2025-07-01T19:00:00", "2025-07-02T23:30:00", "2025-07-02T12:00:00"],
        "Buy Sell": ["Buy", "Sell", "Sell"], "Volume Required": [100, 50, 70],
    })


def test_only_d_minus_1_trades_published_before_cutoff():
    out = mod.asof_features(mod.clean(_raw()), ["2025-07-03"])
    row = out.iloc[0]
    # delivery 2025-07-02 (London) trades: 12:00 sell 70 (published 10:00) admissible;
    # 23:30Z start is 2025-07-03 London -> delivery day D, excluded
    assert row["ic_trades_dm1_count"] == 1
    assert row["ic_trades_dm1_sell_mw"] == 70
    assert row["ic_trades_7d_count"] == 2
    mod.assert_asof(out)
