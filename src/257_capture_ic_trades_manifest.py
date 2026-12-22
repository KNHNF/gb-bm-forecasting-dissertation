"""Live adapter: NESO interconnector trades -> ic_trades_dm1_* manifest fragment.

Admissible for delivery day D: trades whose London delivery day (from Start Time) is D-1 AND
whose `Published DateTime` is strictly before London D0.
Timezone policy (explicit, because the NESO field zone is undocumented):
  * a timestamp carrying Z or an offset is used as given;
  * a naive Published DateTime is read BOTH as UTC and as Europe/London wall clock (ambiguous
    hour -> later, non-existent -> shift forward) and the LATER instant is used. In GMT both
    agree; in BST the UTC reading is 1 h later, so admission is conservative under either truth;
  * a naive Start Time is read as UTC, matching src/199 which built the development features.
If any conservative Published instant is later than the capture that observed it, the UTC
reading is contradicted; capture aborts so the zone question is surfaced, not hidden.
Zero admissible trades is a valid observation (count 0); availability is then the capture time.
"""
import argparse, importlib.util, json, urllib.parse
from pathlib import Path
import pandas as pd

_s = importlib.util.spec_from_file_location("lmc", Path(__file__).parent / "254_live_manifest_common.py")
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
SOURCE = "ic_trades"
API = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCE = "6a928369-bed3-445f-af8a-69cdb2cc5089"


def conservative_instant(values: pd.Series) -> pd.Series:
    out = []
    for v in values.astype(str):
        t = pd.Timestamp(v)
        if t.tzinfo is not None:
            out.append(t.tz_convert("UTC")); continue
        as_utc = t.tz_localize("UTC")
        as_lon = t.tz_localize(C.LONDON, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC")
        out.append(max(as_utc, as_lon))
    return pd.Series(pd.DatetimeIndex(out, tz="UTC"), index=values.index)


def fetch(limit: int = 5000) -> bytes:
    q = urllib.parse.urlencode({"resource_id": RESOURCE, "limit": limit, "sort": "_id desc"})
    return C.http_get(f"{API}?{q}")


def select(raw: bytes, day, captured_at=None):
    """captured_at=None is offline replay of a saved payload (no observation-time check)."""
    d = pd.Timestamp(day).normalize(); cutoff = C.london_d0_utc(d); captured = C.utc(captured_at) if captured_at is not None else None
    f = pd.DataFrame(json.loads(raw)["result"]["records"])
    if f.empty:
        raise ValueError("Empty interconnector trade payload; cannot distinguish no trades from no data")
    f["published_utc"] = conservative_instant(f["Published DateTime"])
    if captured is not None and (f.published_utc > captured).any():
        raise ValueError("Published DateTime later than capture: timezone assumption contradicted")
    start = pd.to_datetime(f["Start Time"], utc=True)
    f["trade_day"] = start.dt.tz_convert(C.LONDON).dt.tz_localize(None).dt.normalize()
    f["volume"] = pd.to_numeric(f["Volume Required"], errors="coerce")
    f["is_buy"] = f["Buy Sell"].astype(str).str.lower().eq("buy")
    day_rows = f[f.trade_day == d - pd.Timedelta(days=1)]
    used = day_rows[day_rows.published_utc < cutoff]
    late = day_rows[day_rows.published_utc >= cutoff]
    vals = {"ic_trades_dm1_count": float(len(used)), "ic_trades_dm1_buy_mw": float(used.loc[used.is_buy, "volume"].sum()),
            "ic_trades_dm1_sell_mw": float(used.loc[~used.is_buy, "volume"].sum())}
    avail = used.published_utc.max() if len(used) else (captured if captured is not None else cutoff - pd.Timedelta(seconds=1))
    ev = {"timezone_policy": "naive Published DateTime -> later of UTC/Europe-London readings; naive Start Time -> UTC (as src/199)",
          "excluded_published_at_or_after_cutoff": int(len(late)),
          "selected_published_utc": [t.isoformat() for t in used.published_utc]}
    return vals, avail, ev


def capture(day, raw: bytes, captured_at, out_root=None) -> Path:
    vals, avail, ev = select(raw, day, captured_at)
    ev.update({"availability_basis": "max admissible Published DateTime (conservative zone)", "endpoint": f"{API}?resource_id={RESOURCE}"})
    return C.write_manifest(day, SOURCE, raw, vals, avail, captured_at, ev, out_root)


def main(day):
    C.guard_live_window(day); raw = fetch(); print(capture(day, raw, pd.Timestamp.now(tz="UTC")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--delivery-date", required=True); main(p.parse_args().delivery_date)
