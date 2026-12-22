import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('dc',ROOT/'src'/'240_dc_feature_ablation_development.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_no_dc_removes_only_dc_columns():
    base=mod.screen().WIDER
    no_dc=[c for c in base if not c.startswith('dc_')]
    assert len(base)-len(no_dc)==4
    assert not any(c.startswith('dc_') for c in no_dc)
