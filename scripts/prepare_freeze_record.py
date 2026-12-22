"""Assemble the docs/261 freeze record from files on disk and CKAN metadata.

Reads no outcome records: the NESO resource is queried with resource_show only. Writes report/freeze/261_freeze_record_DRAFT.{json,md}
(overwritten on each run). With --final it writes 261_freeze_record_FINAL.* instead and refuses to overwrite them.
Never commits, pushes or runs the poller.
"""
import argparse, hashlib, json, subprocess, sys, urllib.request
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = ROOT / "docs" / "261_prospective_evaluation_protocol_v6_DRAFT.md"
NESO_RESOURCE = "1d040751-f77f-4641-9130-d49f8cbfe54f"
FIRST_DAY = "2026-10-18"
OUT = ROOT / "report" / "freeze"


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())
def git(*args): return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def script_hashes():
    files = sorted((ROOT / "src").glob("2[45][0-9]_*.py")) + sorted((ROOT / "src").glob("271_*.py"))
    return {f.name: sha_bytes(f.read_bytes().replace(b"\r\n", b"\n")) for f in files}


def forecast_manifest():
    rows = []
    for f in sorted((ROOT / "results").glob("2[47][14]_prospective_*_2026-*.json")):
        day = f.stem.rsplit("_", 1)[-1]
        if day < FIRST_DAY: continue
        added = git("log", "--diff-filter=A", "--format=%h|%cI|%s", "--", str(f.relative_to(ROOT)).replace("\\", "/"))
        commit, when, msg = (added.splitlines()[-1].split("|", 2) if added else ("uncommitted", "", ""))
        rows.append({"delivery_date": day, "file": f"results/{f.name}", "sha256": sha_file(f), "bytes": f.stat().st_size,
                     "added_in_commit": commit, "commit_time": when, "commit_message": msg})
    return rows


def evidence_by_day():
    out = {}
    snaps = ROOT / "data" / "raw" / "prospective_clean_snapshots"; pays = ROOT / "data" / "raw" / "prospective_clean_source_payloads"
    for d in sorted(p.name for p in snaps.iterdir() if p.is_dir() and p.name >= FIRST_DAY):
        snap = snaps / d / "snapshot.json"
        out[d] = {"snapshot_sha256": sha_file(snap) if snap.exists() else None,
                  "payload_manifests": sorted(m.name.removesuffix(".manifest.json") for m in (pays / d).glob("*.manifest.json")) if (pays / d).exists() else []}
    return out


def provenance_by_day():
    out = {}
    for f in sorted((ROOT / "results").glob("271_prospective_baselines_2026-*.json")):
        p = json.loads(f.read_text())["provenance"]
        out[f.stem.rsplit("_", 1)[-1]] = {"git_commit": p.get("git_commit"), "pip_freeze_sha256": p.get("pip_freeze_sha256"),
                                         "python": p.get("python"), "script_sha256": p.get("script_sha256", {})}
    return out


def ckan_metadata():
    url = f"https://api.neso.energy/api/3/action/resource_show?id={NESO_RESOURCE}"
    with urllib.request.urlopen(url, timeout=60) as r: res = json.loads(r.read())["result"]
    return {"resource_id": NESO_RESOURCE, "name": res.get("name"), "last_modified": res.get("last_modified"),
            "metadata_modified": res.get("metadata_modified"), "read_at_utc": datetime.now(UTC).isoformat(), "records_read": 0}


def environment():
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout.strip()
    cfg = subprocess.run([sys.executable, "-c", "import numpy; numpy.show_config()"], capture_output=True, text=True, check=True).stdout
    return {"python": sys.version.split()[0], "executable": sys.executable, "pip_freeze_sha256": sha_bytes(freeze.encode()),
            "numpy_show_config_sha256": sha_bytes(cfg.encode())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true"); ap.add_argument("--protocol", default=str(PROTOCOL)); a = ap.parse_args()
    protocol = Path(a.protocol).resolve()
    poll_log = ROOT / "data" / "raw" / "neso_daily_balancing_costs" / "polls" / "polls_log.csv"
    current = script_hashes(); prov = provenance_by_day(); env = environment()
    rec = {
        "kind": "FINAL" if a.final else "DRAFT", "prepared_at_utc": datetime.now(UTC).isoformat(),
        "protocol": {"file": str(protocol.relative_to(ROOT)).replace("\\", "/"), "sha256": sha_file(protocol)},
        "git": {"head": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "upstream_status": git("status", "-sb").splitlines()[0],
                "dirty_src_tests_docs": git("status", "--porcelain", "--", "src", "tests", "docs").splitlines()},
        "script_sha256_now": current,
        "days_matching_current_scripts": {d: all(p["script_sha256"].get(k) == v for k, v in current.items()) for d, p in prov.items()},
        "provenance_by_day": {d: {k: v for k, v in p.items() if k != "script_sha256"} for d, p in prov.items()},
        "environment_now": env,
        "pip_freeze_matches_days": {d: p["pip_freeze_sha256"] == env["pip_freeze_sha256"] for d, p in prov.items()},
        "forecast_files": forecast_manifest(), "evidence_by_day": evidence_by_day(),
        "poll_log_tail": poll_log.read_text().strip().splitlines()[-3:] if poll_log.exists() else [],
        "neso_ckan": ckan_metadata(),
    }
    rec["empty_pip_freeze_days"] = [d for d, p in prov.items() if p["pip_freeze_sha256"] == sha_bytes(b"")]
    rec["forecast_manifest_sha256"] =sha_bytes(json.dumps(rec["forecast_files"], sort_keys=True).encode())
    OUT.mkdir(parents=True, exist_ok=True); stem = OUT / f"261_freeze_record_{rec['kind']}"
    mode = "x" if a.final else "w"
    with open(stem.with_suffix(".json"), mode, encoding="utf-8") as fh: json.dump(rec, fh, indent=2)
    lines = [f"# 261 freeze record ({rec['kind']})", "", f"Prepared {rec['prepared_at_utc']}. Freeze time (UTC): " + (git("log", "-1", "--format=%cI") + " (HEAD commit time)" if a.final else "[FILL AT FREEZE]") + ".", "",
             f"- Protocol: `{rec['protocol']['file']}` SHA-256 `{rec['protocol']['sha256']}`",
             f"- Git HEAD `{rec['git']['head']}` ({rec['git']['upstream_status']}); dirty under src/tests/docs: {len(rec['git']['dirty_src_tests_docs'])}",
             f"- Forecast manifest SHA-256 `{rec['forecast_manifest_sha256']}` ({len(rec['forecast_files'])} files)",
             f"- Environment now: Python {env['python']}, pip freeze `{env['pip_freeze_sha256']}`, numpy config `{env['numpy_show_config_sha256']}`",
             f"- Days whose recorded pip freeze hash is the SHA-256 of an empty string (environment not recorded): {', '.join(rec['empty_pip_freeze_days']) or 'none'}",
             f"- NESO CKAN last_modified `{rec['neso_ckan']['last_modified']}` (read {rec['neso_ckan']['read_at_utc']}, records read: 0)",
             "", "## Poll log tail", "", "```", *rec["poll_log_tail"], "```", "",
             "## Days", "", "| Delivery | Scripts match now | pip freeze matches | Commit at capture | Payload manifests |", "|---|---|---|---|---|"]
    for d in sorted(set(prov) | set(rec["evidence_by_day"])):
        lines.append(f"| {d} | {rec['days_matching_current_scripts'].get(d, 'n/a')} | {rec['pip_freeze_matches_days'].get(d, 'n/a')} | "
                     f"{(prov.get(d, {}).get('git_commit') or 'none')[:9]} | {len(rec['evidence_by_day'].get(d, {}).get('payload_manifests', []))} of 6 |")
    lines += ["", "## Forecast files", "", "| Delivery | File | SHA-256 | Added in | Commit time |", "|---|---|---|---|---|"]
    lines += [f"| {r['delivery_date']} | `{r['file']}` | `{r['sha256'][:16]}...` | {r['added_in_commit']} | {r['commit_time']} |" for r in rec["forecast_files"]]
    with open(stem.with_suffix(".md"), mode, encoding="utf-8") as fh: fh.write("\n".join(lines) + "\n")
    print(stem.with_suffix(".md"))


if __name__ == "__main__":
    main()
