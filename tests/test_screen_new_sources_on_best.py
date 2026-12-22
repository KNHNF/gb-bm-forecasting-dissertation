import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent
s = importlib.util.spec_from_file_location("s220", ROOT / "src" / "220_screen_new_sources_on_best.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)

def test_variants_nested_on_best_and_compact():
    v = m.variants("cost", ["217", "218", "219"])
    best = v["best_207_209"]
    assert all(c[:len(best)] == best for c in v.values()) and len(v) == 5
    assert all(len(c) == 3 for _, c in m.NEW.values())
    assert m.EVAL_START.year == 2022
