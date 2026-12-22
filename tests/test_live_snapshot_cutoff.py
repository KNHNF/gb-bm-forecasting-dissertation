import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_live_snapshot_cutoff_is_midnight_at_start_of_delivery_day():
    expected = pd.Timestamp("2026-10-13T00:00:00Z")
    for filename, name in [
        ("140_capture_wind_snapshot.py", "wind_capture"),
        ("142_capture_live_context.py", "context_capture"),
    ]:
        assert load(filename, name).h48_cutoff(pd.Timestamp("2026-10-13")) == expected
