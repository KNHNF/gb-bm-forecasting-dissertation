import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_all_demos_run_from_saved_evidence():
    run = subprocess.run([sys.executable, "scripts/viva_demo.py", "all"], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "REJECTED" in run.stdout and "all arms reproduce" in run.stdout
    assert "3 cost poll complete" in run.stdout
    assert "2026-11-26  Ridge GBP 17.59m  actual GBP 73.82m  signed error GBP -56.23m" in run.stdout
    assert "No advance warning was issued" in run.stdout
    assert "live: actual cost above GBP 14.610m" in run.stdout
