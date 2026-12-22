"""Scheduler entry point: idempotent steps, waiting for 23:49 London, abort on missing manifests, window missed, alert files. No network."""
import datetime as dt
import importlib.util
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chain", ROOT / "scripts" / "run_daily_chain.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
L = ZoneInfo("Europe/London")


class Clock:
    def __init__(self, start): self.t = start
    def now(self): return self.t
    def sleep(self, s): self.t += dt.timedelta(seconds=max(s, 1))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "LOGDIR", tmp_path / "logs"); monkeypatch.setattr(M, "PAY", tmp_path / "pay")
    monkeypatch.setattr(M, "SNAP", tmp_path / "snap"); monkeypatch.setattr(M, "RES", tmp_path / "res")
    for d in ("pay", "snap", "res"): (tmp_path / d).mkdir()
    return tmp_path


def make(env, mode, start, fail=()):
    clock = Clock(start); calls = []
    def runner(args, timeout=900):
        script = Path(args[1]).name if args[0] == M.sys.executable else args[0]
        calls.append(script)
        if script in fail:
            return 1, "boom"
        day = (clock.now() + dt.timedelta(days=1)).date().isoformat()
        pay, snap, res = M.PAY / day, M.SNAP / day, M.RES
        names = {"252_capture_windfor_manifest.py": "windfor", "255_capture_dc_4day_manifest.py": "dc_4day", "256_capture_gas_sap_manifest.py": "gas_sap",
                 "258_capture_school_holiday_manifest.py": "school_holidays", "248_capture_elexon_clean_context.py": "dgws_ndf", "257_capture_ic_trades_manifest.py": "ic_trades"}
        if script in names:
            pay.mkdir(parents=True, exist_ok=True); (pay / f"{names[script]}.manifest.json").write_text("{}")
        elif script.startswith("249"):
            snap.mkdir(parents=True, exist_ok=True); (snap / "snapshot.json").write_text("{}")
        elif script.startswith("244"):
            (res / f"244_prospective_clean_forecast_{day}.json").write_text("{}")
        elif script.startswith("271"):
            (res / f"271_prospective_baselines_{day}.json").write_text("{}")
        return 0, "ok"
    return M.Run(mode, now_fn=clock.now, runner=runner, sleeper=clock.sleep), clock, calls


def test_evening_runs_four_steps_and_is_idempotent(env):
    r, _clock, calls = make(env, "evening", dt.datetime(2026, 10, 19, 18, 15, tzinfo=L))
    M.evening(r); assert r.failed == [] and len(calls) == 4
    M.evening(r); assert len(calls) == 4  # second run skips everything


def test_late_waits_until_2349_then_runs_full_chain(env):
    r0, _, _ = make(env, "evening", dt.datetime(2026, 10, 19, 18, 15, tzinfo=L)); M.evening(r0)
    r, clock, calls = make(env, "late", dt.datetime(2026, 10, 19, 23, 30, tzinfo=L))
    M.late(r)
    assert clock.now().time() >= dt.time(23, 49) and r.failed == []
    assert [c for c in calls if c[:3] in ("248", "257", "249", "244", "271", "269")] == ["248_capture_elexon_clean_context.py", "257_capture_ic_trades_manifest.py",
        "249_merge_clean_snapshot_evidence.py", "244_write_prospective_clean_forecast.py", "271_capture_baselines_and_provenance.py", "269_verify_prospective_evidence.py"]


def test_late_aborts_merge_when_a_manifest_is_missing(env):
    r, _clock, calls = make(env, "late", dt.datetime(2026, 10, 19, 23, 49, 5, tzinfo=L))  # evening manifests absent
    M.late(r)
    assert any(f.startswith("manifests_missing") for f in r.failed) and not any(c.startswith("249") for c in calls)
    assert r.alert() == 1 and list((env / "logs").glob("ALERT_*"))


def test_late_window_missed_after_2358(env):
    r, _clock, calls = make(env, "late", dt.datetime(2026, 10, 19, 23, 58, 30, tzinfo=L))
    M.late(r)
    assert r.failed == ["window_missed"] and calls == []


def test_step_does_not_run_after_cutoff(env):
    r, _clock, calls = make(env, "evening", dt.datetime(2026, 10, 19, 23, 59, 59, tzinfo=L), fail=())
    r.now = lambda: dt.datetime(2026, 10, 20, 0, 0, 1, tzinfo=L)
    M.evening(r)
    assert calls == [] and r.failed


def test_failed_step_retries_once_then_alerts(env):
    r, _clock, calls = make(env, "evening", dt.datetime(2026, 10, 19, 18, 15, tzinfo=L), fail=("255_capture_dc_4day_manifest.py",))
    M.evening(r)
    assert calls.count("255_capture_dc_4day_manifest.py") == 2 and r.failed == ["dc_4day"] and r.alert() == 1


def test_simple_mode_uses_exit_code(env):
    r, _clock, _calls = make(env, "poll", dt.datetime(2026, 10, 19, 12, 10, tzinfo=L))
    M.simple(r, "src/267_poll_neso_daily_cost.py", "poll"); assert r.failed == []
    r2, _clock, _calls = make(env, "poll", dt.datetime(2026, 10, 19, 12, 10, tzinfo=L), fail=("267_poll_neso_daily_cost.py",))
    M.simple(r2, "src/267_poll_neso_daily_cost.py", "poll"); assert r2.failed == ["poll"]


def test_ping_reports_failure_and_only_a_real_late_success(env, monkeypatch):
    sent = []

    class Reply:
        def close(self): pass

    monkeypatch.setattr(M.urllib.request, "urlopen", lambda url, data, timeout: sent.append((url, data.decode())) or Reply())
    r, _clock, _calls = make(env, "late", dt.datetime(2026, 10, 19, 23, 49, 5, tzinfo=L))
    r.ping()
    monkeypatch.setenv("GBBM_PING_URL", "https://example.invalid/abc/")
    r.ping()  # no forecast and no failure: stay silent so the missing ping raises the alarm
    assert sent == []
    r.failed = ["dgws_ndf"]; r.ping()
    assert sent[-1] == ("https://example.invalid/abc/fail", "mode=late delivery=2026-10-20 failed: dgws_ndf")
    r.failed = []; (M.RES / "244_prospective_clean_forecast_2026-10-20.json").write_text("{}"); r.ping()
    assert sent[-1][0] == "https://example.invalid/abc"

    def down(url, data, timeout): raise OSError("no network")
    monkeypatch.setattr(M.urllib.request, "urlopen", down)
    r.ping()
    assert "ping failed: OSError" in r.logfile.read_text(encoding="utf-8")


def test_result_commit_leaves_other_staged_files_alone(env, monkeypatch, tmp_path):
    repo = tmp_path / "repo"; (repo / "results").mkdir(parents=True)
    def git(*a): return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], cwd=repo, capture_output=True, text=True, check=False)
    git("init", "-q"); (repo / "other.txt").write_text("x"); git("add", "other.txt")
    (repo / "results/244_prospective_clean_forecast_2026-10-20.json").write_text("{}")
    monkeypatch.setattr(M, "ROOT", repo)
    r, _clock, _calls = make(env, "late", dt.datetime(2026, 10, 19, 23, 49, 5, tzinfo=L))
    r.runner = lambda args, timeout=0: ((p := git(*args[1:])).returncode, p.stdout + p.stderr) if args[1] != "push" else (0, "")
    M.git_push(r, "2026-10-20")
    assert git("ls-tree", "-r", "--name-only", "HEAD").stdout.split() == ["results/244_prospective_clean_forecast_2026-10-20.json"]
    assert git("diff", "--cached", "--name-only").stdout.split() == ["other.txt"]
