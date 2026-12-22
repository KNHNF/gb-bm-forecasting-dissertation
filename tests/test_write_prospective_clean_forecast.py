import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('live',ROOT/'src'/'244_write_prospective_clean_forecast.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_snapshot_requires_all_clean_features(tmp_path):
    path=tmp_path/'snapshot.json'; path.write_text('{"delivery_date":"2026-10-20","captured_at_utc":"2026-10-19T22:00:00Z","cutoff_utc":"2026-10-19T23:00:00Z"}')
    with pytest.raises(ValueError,match='missing fields'):
        mod.load_snapshot(path)

def test_snapshot_rejects_capture_after_cutoff(tmp_path):
    fields={name:1.0 for name in mod.FEATURES}; fields.update({'delivery_date':'2026-10-20','captured_at_utc':'2026-10-20T00:01:00Z','cutoff_utc':'2026-10-20T00:00:00Z'})
    path=tmp_path/'snapshot.json'; path.write_text(json.dumps(fields))
    with pytest.raises(ValueError,match='before its cut-off'):
        mod.load_snapshot(path)
