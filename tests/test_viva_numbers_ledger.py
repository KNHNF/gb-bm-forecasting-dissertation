import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_viva_numbers_ledger.py"
SPEC = importlib.util.spec_from_file_location("build_viva_numbers_ledger", SCRIPT)
ledger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ledger)


def test_registry_is_development_only():
    names = [
        name.lower()
        for source in ledger.SOURCES
        for name in (source["evidence"], source["producer"], *source["inputs"])
    ]
    assert all(not any(token in name for token in ledger.FORBIDDEN) for name in names)


def test_flatten_json_keeps_numeric_leaves_only():
    rows = list(ledger.flatten_json({"a": {"b": 2}, "c": [3.5, "x"], "d": True}))
    assert rows == [(('a', 'b'), 2), (('c', '0'), 3.5)]
