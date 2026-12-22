import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("risk_models", ROOT / "src" / "31_neso_daily_risk_models.py")
risk_models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(risk_models)


def test_expected_chunk_count_uses_fixed_chunk_size(monkeypatch):
    monkeypatch.setattr(
        risk_models,
        "load_labels",
        lambda: (pd.DataFrame(), pd.DataFrame({"date": range(25)})),
    )

    assert risk_models.expected_chunk_count() == 3
