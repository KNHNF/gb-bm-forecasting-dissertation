"""Recompute and check the prospective evidence chain for one or all delivery dates, from the files on disk only.

Checks per delivery date D: every manifest raw file exists and matches its SHA-256; every source_available_at_utc is before the
London D0 cut-off and not after capture; capture times are before the cut-off; the snapshot hash recorded in the forecast file
matches the snapshot on disk; the forecast was created before the cut-off; the snapshot values equal the manifest values.
Read-only. Exit status 1 if any check fails.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
PAY = ROOT / "data" / "raw" / "prospective_clean_source_payloads"; SNAP = ROOT / "data" / "raw" / "prospective_clean_snapshots"; RES = ROOT / "results"
EXPECTED = {"dgws_ndf", "windfor", "dc_4day", "gas_sap", "ic_trades", "school_holidays"}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def cutoff(day): return pd.Timestamp(day).tz_localize("Europe/London").tz_convert("UTC")

def verify(day, pay=PAY, snap=SNAP, res=RES):
    out = []; ok = lambda name, cond, detail="": out.append((name, bool(cond), detail))
    c = cutoff(day); folder = pay / day
    manifests = sorted(folder.glob("*.manifest.json")) if folder.exists() else []
    ok("six manifests present", {m.name.removesuffix(".manifest.json") for m in manifests} == EXPECTED, ",".join(m.name for m in manifests))
    values = {}
    for m in manifests:
        x = json.loads(m.read_text(encoding="utf-8"))
        ok(f"{m.name} delivery date and cut-off", x["delivery_date"] == day and pd.Timestamp(x["cutoff_utc"]) == c)
        cap = pd.Timestamp(x["captured_at_utc"]); ok(f"{m.name} captured before cut-off", cap < c, str(cap))
        for s in x["sources"]:
            raw = m.parent / s["raw_file"]
            ok(f"{s['source']} raw file hash", raw.is_file() and sha(raw) == s["raw_sha256"])
            av = pd.Timestamp(s["source_available_at_utc"]); av = av.tz_localize("UTC") if av.tzinfo is None else av
            ok(f"{s['source']} available before cut-off", av < c, str(av)); ok(f"{s['source']} available not after capture", av <= cap, f"{av} vs {cap}")
            values.update(s["values"])
    sp = snap / day / "snapshot.json"
    if sp.exists():
        s = json.loads(sp.read_text(encoding="utf-8"))
        ok("snapshot captured before cut-off", pd.Timestamp(s["captured_at_utc"]) < c)
        ok("snapshot values equal manifest values", all(s.get(k) == v for k, v in values.items()), "")
        fp = res / f"244_prospective_clean_forecast_{day}.json"
        ok("forecast file exists", fp.exists())
        if fp.exists():
            f = json.loads(fp.read_text(encoding="utf-8"))
            ok("forecast snapshot hash matches", f["snapshot_sha256"] == sha(sp)); ok("forecast created before cut-off", pd.Timestamp(f["forecast_created_at_utc"]) < c, f["forecast_created_at_utc"])
    else:
        ok("snapshot exists", False, "no snapshot yet")
    return out

def main():
    p = argparse.ArgumentParser(); p.add_argument("--delivery-date", action="append"); a = p.parse_args()
    days = a.delivery_date or sorted(d.name for d in PAY.iterdir() if d.is_dir() and d.name[:2] == "20")
    bad = 0
    for d in days:
        r = verify(d); fails = [x for x in r if not x[1]]; bad += len(fails)
        print(f"{d}: {len(r) - len(fails)}/{len(r)} checks passed"); [print(f"  FAIL {n} {det}") for n, _, det in fails]
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
