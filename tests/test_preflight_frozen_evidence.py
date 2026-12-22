"""Break a temporary copy of the saved evidence in one place and expect one named failure."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "preflight_frozen_evidence.py"
spec = importlib.util.spec_from_file_location("preflight", SCRIPT)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)

DAY = "2026-11-13"
FORECAST = f"forecasts/244_prospective_clean_forecast_{DAY}.json"
BASELINE = f"forecasts/271_prospective_baselines_{DAY}.json"
SCORE = "277_protocol261_score_dissertation_look.json"


@pytest.fixture
def folder(tmp_path):
    return Path(shutil.copytree(preflight.DEFAULT, tmp_path / "evidence"))


def edit(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_saved_evidence_passes_and_reports_known_limits():
    problems, gaps, short = preflight.check(preflight.DEFAULT)
    assert problems == []
    assert len(gaps) == 38 and gaps["2026-11-27"] == 37
    assert short == [f"2026-11-{d}" for d in range(19, 26)]


@pytest.mark.parametrize("target,change,expected", [
    (FORECAST, lambda x: x["models"].update(ridge=1.0), "forecast hash"),
    (BASELINE, lambda x: x["arms"].pop("B3"), "baseline names"),
    (BASELINE, lambda x: x["arms"]["B2"].update(value=float("nan")), "finite values"),
    (BASELINE, lambda x: x.update(created_at_utc="2026-11-13T00:00:00+00:00"), "created before"),
    (BASELINE, lambda x: x.update(cutoff_utc="2026-11-13T06:00:00+00:00"), "cut-off is London midnight"),
    (FORECAST, lambda x: x.update(label_embargo_days=1, training_label_end="2026-11-12"), "fixed 15-day"),
    (SCORE, lambda x: x["results"]["secondary"]["arms"].pop("B6"), "eight score arms"),
    (SCORE, lambda x: x["flow"][0].update(status="unpublished"), "same 35 dates"),
    (SCORE, lambda x: x["flow"].append(x["flow"][-1]), "38 dates in the score flow"),
])
def test_metadata_faults_fail(folder, target, change, expected):
    edit(folder / target, change)
    assert any(expected in p for p in preflight.check(folder)[0])


@pytest.mark.parametrize("old,new,expected", [
    ("2026-10-22,", "2026-10-21,", "35 unique"),
    ("2026-10-25,", "2026-11-08,", "35 unique"),
    (",50,", ",48,", "London period counts"),
])
def test_outcome_faults_fail(folder, old, new, expected):
    path = folder / "outcomes_35_14dec2026.csv"
    path.write_bytes(path.read_bytes().replace(old.encode(), new.encode(), 1))
    problems = preflight.check(folder)[0]
    assert any(expected in p for p in problems) and "outcome file hash" in problems


def test_missing_and_extra_files_fail(folder):
    (folder / BASELINE).rename(folder / "forecasts" / "copy.json")
    assert len([p for p in preflight.check(folder)[0] if p.startswith("missing or unexpected")]) == 2


def test_failure_survives_optimised_python(folder):
    path = folder / "outcomes_35_14dec2026.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    run = subprocess.run([sys.executable, "-O", str(SCRIPT), str(folder)], capture_output=True, text=True, check=False)
    assert run.returncode == 1 and "FAIL outcome file hash" in run.stdout
