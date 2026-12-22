"""Clock-change week (BST ends 25 Oct 2026): delivery day, cut-off and the 23:49 wait must follow London time on both machines. No network."""
import datetime as dt
import importlib.util
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chain", ROOT / "scripts" / "run_daily_chain.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
L, UTC = ZoneInfo("Europe/London"), ZoneInfo("UTC")


def run_at(utc_start, monkeypatch, tmp_path):
    monkeypatch.setattr(M, "LOGDIR", tmp_path)
    t = [utc_start.astimezone(L)]
    def sleep(s): t[0] += dt.timedelta(seconds=max(s, 1))
    return M.Run("late", now_fn=lambda: t[0].astimezone(L), runner=lambda a, timeout=900: (0, ""), sleeper=sleep), t


def test_night_before_the_50_period_day(monkeypatch, tmp_path):
    r, t = run_at(dt.datetime(2026, 10, 24, 22, 30, tzinfo=UTC), monkeypatch, tmp_path)  # server cron start, BST
    assert r.day == "2026-10-25" and r.cutoff().astimezone(UTC) == dt.datetime(2026, 10, 24, 23, 0, tzinfo=UTC)
    assert M.wait_for_capture_time(r) and t[0].astimezone(UTC) == dt.datetime(2026, 10, 24, 22, 49, tzinfo=UTC)


def test_night_after_the_change_waits_until_2349_gmt(monkeypatch, tmp_path):
    r, t = run_at(dt.datetime(2026, 10, 25, 22, 30, tzinfo=UTC), monkeypatch, tmp_path)  # same cron time, now GMT
    assert r.day == "2026-10-26" and r.cutoff().astimezone(UTC) == dt.datetime(2026, 10, 26, 0, 0, tzinfo=UTC)
    assert M.wait_for_capture_time(r) and t[0].astimezone(UTC) == dt.datetime(2026, 10, 25, 23, 49, tzinfo=UTC)
    assert t[0] < r.cutoff()


def test_laptop_start_2330_local_on_change_night(monkeypatch, tmp_path):
    r, t = run_at(dt.datetime(2026, 10, 25, 23, 30, tzinfo=UTC), monkeypatch, tmp_path)
    assert r.day == "2026-10-26" and M.wait_for_capture_time(r) and t[0].time() >= dt.time(23, 49)


def test_backup_destination_is_configurable(monkeypatch):
    spec2 = importlib.util.spec_from_file_location("bk", ROOT / "scripts" / "backup_evidence.py")
    monkeypatch.setenv("GBBM_BACKUP_DIR", "/tmp/x")
    B = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(B)
    assert B.DEST == Path("/tmp/x")
