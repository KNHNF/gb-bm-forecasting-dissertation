"""Shared helpers for the prospective clean live source adapters (255-258).

Every adapter writes one immutable manifest fragment in the exact shape that
src/249_merge_clean_snapshot_evidence.py consumes:
  {delivery_date, cutoff_utc, captured_at_utc,
   sources: [{source, raw_file, raw_sha256, source_available_at_utc, values, ...evidence}]}
Invariants enforced here: source_available_at_utc <= captured_at_utc < cutoff_utc
(cut-off = 00:00 Europe/London on delivery day D, DST-aware), finite values,
and no overwrite of an existing raw payload or manifest.
"""
import hashlib, json, math, time, urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data" / "raw" / "prospective_clean_source_payloads"
LONDON = "Europe/London"
CUTOFF_RULE = "headline_london_D0"
UA = {"User-Agent": "Mozilla/5.0 (gb-bm-forecasting research)"}


def write_new(path: Path, body: bytes) -> None:
    """Exclusive creation: the shared date folder may exist, an evidence file may not."""
    with open(path, "xb") as fh:
        fh.write(body)


def london_d0_utc(day) -> pd.Timestamp:
    """00:00 Europe/London at the start of delivery day `day`, in UTC."""
    d = pd.Timestamp(day)
    if d.tzinfo is not None:
        d = d.tz_convert(LONDON).tz_localize(None)
    return d.normalize().tz_localize(LONDON).tz_convert("UTC")


def utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware")
    return t.tz_convert("UTC")


def localize_london_late(naive: pd.Series) -> pd.Series:
    """Interpret naive London wall-clock times; ambiguous autumn hour -> later instant,
    non-existent spring hour -> shifted forward. Both choices are conservative."""
    naive = pd.to_datetime(naive)
    late = naive.dt.tz_localize(LONDON, ambiguous=pd.Series(False, index=naive.index).to_numpy(), nonexistent="shift_forward")
    return late.dt.tz_convert("UTC")


def http_get(url: str, timeout: int = 120) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def guard_live_window(day, now=None) -> pd.Timestamp:
    c = london_d0_utc(day)
    now = utc(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now >= c:
        raise ValueError("Capture must be before London D0")
    return c


def write_manifest(day, source: str, raw: bytes, values: dict, available_at, captured_at,
                   evidence: dict | None = None, out_root: Path | None = None) -> Path:
    d = pd.Timestamp(day).normalize(); cutoff = london_d0_utc(d)
    available, captured = utc(available_at), utc(captured_at)
    if available >= cutoff:
        raise ValueError("Source availability is at or after London D0")
    if captured >= cutoff:
        raise ValueError("Capture is at or after London D0")
    if available > captured:
        raise ValueError("Source availability is later than the capture that observed it")
    clean = {}
    for k, v in values.items():
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value for {k}")
        clean[k] = v
    folder = (out_root or OUT) / str(d.date()); folder.mkdir(parents=True, exist_ok=True)
    raw_path, man_path = folder / f"{source}.raw", folder / f"{source}.manifest.json"
    if raw_path.exists() or man_path.exists():
        raise FileExistsError(f"Refusing to overwrite {source} evidence for {d.date()}")
    write_new(raw_path, raw)
    src = {"source": source, "raw_file": raw_path.name, "raw_sha256": hashlib.sha256(raw).hexdigest(),
           "source_available_at_utc": available.isoformat(), "values": clean, "cutoff_rule": CUTOFF_RULE}
    src.update(evidence or {})
    rec = {"delivery_date": str(d.date()), "cutoff_utc": cutoff.isoformat(),
           "captured_at_utc": captured.isoformat(), "sources": [src]}
    write_new(man_path, json.dumps(rec, indent=2, default=str).encode("utf-8"))
    return man_path
