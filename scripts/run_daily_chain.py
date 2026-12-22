"""Plain-Python entry point for the prospective capture chain, run by Windows Task Scheduler.

Modes (delivery date D is always tomorrow's London date):
  evening  WINDFOR, DC, SAP and school holidays for D (src/252, 255, 256, 258)
  late     waits until 23:49 London, then DGWS+NDF (248), interconnector trades (257), merge (249), forecast (244),
           baselines (271), the verifier (269), and a best-effort git commit and push of the result files
  poll     NESO daily-cost feed poll (src/267)
  backup   evidence backup (scripts/backup_evidence.py)
  selftest checks the scheduler context: Python, paths, write access and git access (read-only)
All underlying scripts are write-once, so a re-run is safe: a step whose output already exists is skipped. Each run writes a log to
logs/daily_chain/ and, on failure, an ALERT file. If GBBM_PING_URL is set (a healthchecks.io check URL), a failure of any
mode is posted to <url>/fail, and a late run whose forecast exists pings <url>, so a run that never happens is noticed too.
Refuses to capture at or after the London D0 cut-off.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / "logs" / "daily_chain"
PAY = ROOT / "data" / "raw" / "prospective_clean_source_payloads"
SNAP = ROOT / "data" / "raw" / "prospective_clean_snapshots"
RES = ROOT / "results"
LONDON = ZoneInfo("Europe/London")
SIX = ["dgws_ndf", "windfor", "dc_4day", "gas_sap", "ic_trades", "school_holidays"]
CAPTURE_AT = dt.time(23, 49, 0)
LATEST_START = dt.time(23, 58, 0)


class Run:
    def __init__(self, mode, now_fn=None, runner=None, sleeper=time.sleep):
        self.mode = mode
        self.now = now_fn or (lambda: dt.datetime.now(LONDON))
        self.runner = runner or self._subprocess
        self.sleep = sleeper
        self.failed = []
        n = self.now()
        self.day = (n + dt.timedelta(days=1)).date().isoformat()
        LOGDIR.mkdir(parents=True, exist_ok=True)
        self.logfile = LOGDIR / f"{n:%Y-%m-%d}_{mode}.log"

    def cutoff(self):
        d = dt.date.fromisoformat(self.day)
        return dt.datetime(d.year, d.month, d.day, 0, 0, tzinfo=LONDON)

    def log(self, msg):
        line = f"{self.now():%Y-%m-%d %H:%M:%S %Z} {msg}"
        print(line, flush=True)
        with open(self.logfile, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _subprocess(self, args, timeout=900):
        p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")

    def step(self, name, script, done=None, extra=None, retries=1, wait=20):
        if done is not None and done():
            self.log(f"{name}: already done, skipped")
            return True
        args = [sys.executable, str(ROOT / script)] + (extra or [])
        for attempt in range(1 + retries):
            if attempt:
                self.log(f"{name}: retrying")
                self.sleep(wait)
            if self.now() >= self.cutoff() and self.mode in ("evening", "late"):
                self.log(f"{name}: cut-off passed, not running")
                break
            code, out = self.runner(args)
            tail = " | ".join(out.strip().splitlines()[-3:]) if out.strip() else ""
            self.log(f"{name}: exit {code} {tail[:400]}")
            if (done() if done is not None else code == 0):
                return True
        self.failed.append(name)
        self.log(f"{name}: FAILED")
        return False

    def alert(self):
        if self.failed:
            text = f"{self.now():%Y-%m-%d %H:%M} mode={self.mode} delivery={self.day} failed steps: {', '.join(self.failed)}. See {self.logfile.name}.\n"
            (LOGDIR / f"ALERT_{self.now():%Y-%m-%d}_{self.mode}.txt").write_text(text, encoding="utf-8")
            self.log("ALERT written: " + text.strip())
        return 1 if self.failed else 0

    def ping(self):
        url = os.environ.get("GBBM_PING_URL", "").rstrip("/")
        done = self.mode == "late" and (RES / f"244_prospective_clean_forecast_{self.day}.json").exists()
        if not url or not (self.failed or done):
            return
        body = f"mode={self.mode} delivery={self.day} failed: {', '.join(self.failed) or 'none'}"
        try:
            urllib.request.urlopen(url + ("/fail" if self.failed else ""), data=body.encode(), timeout=20).close()
        except Exception as e:  # notification must never change the run's outcome
            self.log(f"ping failed: {type(e).__name__}")

    def manifest(self, source):
        return PAY / self.day / f"{source}.manifest.json"


def evening(r):
    d = r.day
    r.step("windfor", "src/252_capture_windfor_manifest.py", lambda: r.manifest("windfor").exists(), ["--delivery-date", d])
    r.step("dc_4day", "src/255_capture_dc_4day_manifest.py", lambda: r.manifest("dc_4day").exists(), ["--delivery-date", d])
    r.step("gas_sap", "src/256_capture_gas_sap_manifest.py", lambda: r.manifest("gas_sap").exists(), ["--delivery-date", d])
    r.step("school_holidays", "src/258_capture_school_holiday_manifest.py", lambda: r.manifest("school_holidays").exists(), ["--delivery-date", d])


def wait_for_capture_time(r):
    n = r.now()
    target = dt.datetime.combine(n.date(), CAPTURE_AT, tzinfo=LONDON)
    if n.time() < dt.time(21, 0):
        r.log("late: started before 21:00 London (missed-task catch-up), not waiting for capture time")
        return False
    if n.time() >= LATEST_START:
        r.log("late: past 23:58 London, window missed")
        r.failed.append("window_missed")
        return False
    while r.now() < target:
        r.sleep(min(5, max(0.0, (target - r.now()).total_seconds())))
    r.log("late: 23:49 London reached")
    return True


def late(r):
    d = r.day
    if not wait_for_capture_time(r):
        return
    r.step("dgws_ndf", "src/248_capture_elexon_clean_context.py", lambda: r.manifest("dgws_ndf").exists(), ["--delivery-date", d], retries=9, wait=45)
    r.step("ic_trades", "src/257_capture_ic_trades_manifest.py", lambda: r.manifest("ic_trades").exists(), ["--delivery-date", d])
    missing = [s for s in SIX if not r.manifest(s).exists()]
    if missing:
        r.log(f"late: manifests missing {missing}; not merging")
        r.failed.append("manifests_missing:" + ",".join(missing))
        return
    manifests = [x for s in SIX for x in ("--manifest", str(r.manifest(s)))]
    r.step("merge", "src/249_merge_clean_snapshot_evidence.py", lambda: (SNAP / d / "snapshot.json").exists(), ["--delivery-date", d] + manifests)
    forecast = RES / f"244_prospective_clean_forecast_{d}.json"
    r.step("forecast", "src/244_write_prospective_clean_forecast.py", forecast.exists, ["--snapshot", str(SNAP / d / "snapshot.json")])
    baselines = RES / f"271_prospective_baselines_{d}.json"
    r.step("baselines", "src/271_capture_baselines_and_provenance.py", baselines.exists, ["--delivery-date", d])
    code, out = r.runner([sys.executable, str(ROOT / "src/269_verify_prospective_evidence.py"), "--delivery-date", d])
    r.log(f"verify: exit {code} {out.strip().splitlines()[-1] if out.strip() else ''}")
    if code != 0:
        r.failed.append("verify")
    if getattr(r, "push", True):
        git_push(r, d)


def git_push(r, d):
    branch = getattr(r, "push_branch", None)
    files = [f"results/244_prospective_clean_forecast_{d}.json", f"results/271_prospective_baselines_{d}.json"]
    existing = [f for f in files if (ROOT / f).exists()]
    if not existing:
        return
    for args in (["git", "add"] + existing, ["git", "commit", "-q", "-m", f"Save the forecast and baselines for delivery {d} before the cut-off", "--"] + existing, ["git", "push", "origin", f"HEAD:refs/heads/{branch}" if branch else "main"]):
        code, out = r.runner(args, 120)
        r.log(f"{' '.join(args[:2])}: exit {code} {out.strip().splitlines()[-1][:160] if out.strip() else ''}")
        if code != 0 and args[1] != "commit":
            r.log("git step failed; push the results manually (best-effort only)")
            return


def simple(r, script, name):
    r.step(name, script, None, retries=1)


def selftest(r):
    r.log(f"python {sys.version.split()[0]} at {sys.executable}")
    r.log(f"repo {ROOT} exists={ROOT.exists()}")
    probe = LOGDIR / "write_probe.txt"
    probe.write_text("ok", encoding="utf-8")
    r.log(f"write access ok={probe.read_text(encoding='utf-8') == 'ok'}")
    code, out = r.runner(["git", "ls-remote", "origin", "HEAD"], 60)
    r.log(f"git ls-remote exit {code} {out.strip()[:120]}")
    if code != 0:
        r.failed.append("git_remote")
    code, out = r.runner([sys.executable, "-c", "import pandas, sklearn, scipy; print('imports ok')"], 120)
    r.log(f"imports exit {code} {out.strip()}")
    if code != 0:
        r.failed.append("imports")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["evening", "late", "poll", "backup", "selftest"])
    p.add_argument("--no-push", action="store_true", help="shadow runs (server) must not push results")
    p.add_argument("--push-branch", help="push result commits to this branch instead of main (server evidence branch)")
    a = p.parse_args(argv)
    r = Run(a.mode)
    r.push = not a.no_push
    r.push_branch = a.push_branch
    r.log(f"start mode={a.mode} delivery={r.day}")
    try:
        {"evening": evening, "late": late, "selftest": selftest,
         "poll": lambda x: simple(x, "src/267_poll_neso_daily_cost.py", "poll"),
         "backup": lambda x: simple(x, "scripts/backup_evidence.py", "backup")}[a.mode](r)
    except Exception as e:  # never let the scheduler task die silently
        r.log(f"unhandled error: {e!r}")
        r.failed.append("unhandled")
    code = r.alert()
    r.ping()
    r.log(f"end exit={code}")
    sys.exit(code)


if __name__ == "__main__":
    main()
