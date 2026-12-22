"""Zip the irreplaceable evidence (live captures, NESO snapshots, external pulls, results) with a SHA-256 manifest.

Writes to GBBM_BACKUP_DIR, or a default folder on this machine (protects against deletion, not disk failure).
Never overwrites or deletes an existing backup; each run adds a new timestamped archive. Copy the folder off the machine regularly.
"""
import datetime
import hashlib
import json
import os
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEST = Path(os.environ.get("GBBM_BACKUP_DIR") or Path.home() / "backups" / "gb-bm")
PARTS = ["data/raw/prospective_clean_source_payloads", "data/raw/prospective_snapshots", "data/raw/neso_daily_balancing_costs",
         "data/raw/bsuos_daily_costs", "data/raw/system_prices", "data/raw/neso_reserve_requirements", "data/external",
         "data/processed/clean_daily_development_features.parquet", "data/processed/clean_daily_development_features.meta.json",
         "data/processed/neso_daily_target.parquet", "report/repro_pack_daily", "literature", "results", "report/drafts", "docs"]

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%dT%H%M")
    zpath = DEST / f"gb-bm-evidence_{stamp}.zip"
    if zpath.exists():
        raise FileExistsError(zpath)
    manifest = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for part in PARTS:
            p = REPO / part
            files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()] if p.exists() else []
            for f in files:
                rel = f.relative_to(REPO).as_posix(); body = f.read_bytes()
                z.write(f, rel); manifest.append({"path": rel, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
    (DEST / f"gb-bm-evidence_{stamp}.manifest.json").write_text(json.dumps({"created": stamp, "files": manifest}, indent=1), encoding="utf-8")
    zh = hashlib.sha256(zpath.read_bytes()).hexdigest()
    (DEST / f"gb-bm-evidence_{stamp}.zip.sha256").write_text(f"{zh}  {zpath.name}\n", encoding="utf-8")
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
    if bad:
        raise RuntimeError(f"corrupt entry {bad}")
    print(f"{zpath.name}: {len(manifest)} files, {zpath.stat().st_size / 1e6:.0f} MB, sha256 {zh[:16]}")

if __name__ == "__main__":
    main()
