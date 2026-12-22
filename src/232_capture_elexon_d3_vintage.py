"""Capture an immutable prospective Elexon D-3 vintage before delivery day D.

This is an evidence collector, not a feature builder or forecasting script.  It
stores the raw responses which were served shortly before the London D0 cut-off
for the D-3 EBOCF, DISBSAD and system-price inputs.  It cannot reconstruct
historical vintages and it must not be used to repair retired experiment 228.
"""

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path(__file__).parent.parent
SNAPSHOTS = ROOT / "data" / "raw" / "prospective_elexon_vintages"
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
LOOKBACK = timedelta(minutes=15)
USER_AGENT = "gb-bm-forecasting research"


def london_cutoff_utc(delivery_date: str | pd.Timestamp) -> datetime:
    """Return 00:00 Europe/London at the start of delivery day D, in UTC."""
    date = pd.Timestamp(delivery_date).normalize()
    return date.tz_localize("Europe/London").tz_convert("UTC").to_pydatetime()


def capture_window(delivery_date: str | pd.Timestamp, captured_at: datetime) -> None:
    """Reject snapshots that cannot show the value known before D begins."""
    if captured_at.tzinfo is None:
        raise ValueError("captured_at must be timezone-aware")
    cutoff = london_cutoff_utc(delivery_date)
    captured_at = captured_at.astimezone(UTC)
    if captured_at >= cutoff:
        raise ValueError("Capture must occur strictly before the London D0 cut-off")
    if captured_at < cutoff - LOOKBACK:
        raise ValueError("Capture is too early to evidence the D0 vintage")


def source_date(delivery_date: str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(delivery_date).normalize() - pd.Timedelta(days=3)


def source_urls(settlement_date: pd.Timestamp) -> dict[str, str]:
    day = settlement_date.strftime("%Y-%m-%d")
    next_day = (settlement_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    disbsad = urlencode({"from": f"{day}T00:00Z", "to": f"{next_day}T00:00Z", "format": "json"})
    return {
        "ebocf_offer": f"{BASE}/balancing/settlement/indicative/cashflows/all/offer/{day}?format=json",
        "ebocf_bid": f"{BASE}/balancing/settlement/indicative/cashflows/all/bid/{day}?format=json",
        "disbsad": f"{BASE}/datasets/DISBSAD?{disbsad}",
        "system_prices": f"{BASE}/balancing/settlement/system-prices/{day}?format=json",
    }


def fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=120) as response:
        return response.read()


def validate_json(payload: bytes, source_name: str) -> None:
    parsed = json.loads(payload)
    if not isinstance(parsed, dict) or "data" not in parsed:
        raise ValueError(f"{source_name} response has no data field")


def capture(delivery_date: str, captured_at: datetime, output_root: Path, fetcher=fetch) -> Path:
    """Write one immutable source-date snapshot and return its manifest path."""
    capture_window(delivery_date, captured_at)
    captured_at = captured_at.astimezone(UTC)
    delivery = pd.Timestamp(delivery_date).normalize()
    source = source_date(delivery)
    final_dir = output_root / delivery.strftime("%Y-%m-%d")
    if final_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing capture: {final_dir}")
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = output_root / f".{delivery:%Y-%m-%d}.{captured_at:%Y%m%dT%H%M%SZ}.tmp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    entries = []
    try:
        for name, url in source_urls(source).items():
            payload = fetcher(url)
            validate_json(payload, name)
            file_name = f"{name}.json"
            path = temp_dir / file_name
            path.write_bytes(payload)
            entries.append({
                "source": name,
                "url": url,
                "file": file_name,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            })
        manifest = {
            "scope": "prospective raw vintage evidence only, not a historical reconstruction or model feature",
            "delivery_date": delivery.strftime("%Y-%m-%d"),
            "settlement_date": source.strftime("%Y-%m-%d"),
            "cutoff_utc": london_cutoff_utc(delivery).isoformat(),
            "captured_at_utc": captured_at.isoformat(),
            "capture_window_minutes": int(LOOKBACK.total_seconds() / 60),
            "sources": entries,
        }
        body = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        manifest["manifest_sha256"] = hashlib.sha256(body).hexdigest()
        (temp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temp_dir, final_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise
    return final_dir / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery-date", required=True, help="Delivery day D, YYYY-MM-DD")
    args = parser.parse_args()
    manifest = capture(args.delivery_date, datetime.now(UTC), SNAPSHOTS)
    print(f"manifest: {manifest}")


if __name__ == "__main__":
    main()
