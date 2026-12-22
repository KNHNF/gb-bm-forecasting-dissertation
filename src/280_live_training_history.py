"""Training history that follows protocol 261: development table plus saved live snapshots, labelled from the NESO feed.

Not wired into src/244 yet. src/244 is in the frozen manifest, so it changes only after the 14 December 2026 scoring, as a new
protocol version. Use build_history() as the `history` argument of src/244 forecast(), and check_training_window() in the verifier.
Run from the repository root: the period rule comes from src/282, which loads its sources from the working directory.
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
SNAPSHOTS = ROOT / "data" / "raw" / "prospective_clean_snapshots"
POLLS = ROOT / "data" / "raw" / "neso_daily_balancing_costs" / "polls"
COMPONENTS = ["Energy Imbalance", "Frequency Control", "Positive Reserve", "Negative Reserve", "Constraints", "Other"]
EMBARGO = 15
# src/267 names a poll by its start time, so the download can finish later.
POLL_MARGIN = pd.Timedelta(minutes=30)


def _load(file):
    spec = importlib.util.spec_from_file_location("p" + file[:3], Path(__file__).parent / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def cutoff_utc(day) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize("Europe/London").tz_convert("UTC")


def select_poll(folder: Path, delivery: pd.Timestamp) -> Path:
    """Newest poll that started at least POLL_MARGIN before the delivery cut-off."""
    latest = cutoff_utc(delivery) - POLL_MARGIN
    ok = [f for f in sorted(folder.glob("poll_*.parquet")) if pd.to_datetime(f.stem, format="poll_%Y%m%dT%H%M%SZ", utc=True) <= latest]
    if not ok:
        raise ValueError(f"No poll before the cut-off for {delivery.date()}")
    return ok[-1]


def daily_labels(poll: pd.DataFrame, delivery: pd.Timestamp) -> pd.DataFrame:
    """Sum the six components per settlement date. Keep only days with every London period once and no missing component."""
    feed = poll.assign(neso_total=poll[COMPONENTS].sum(axis=1, skipna=False))
    feed = _load("282_shadow_capture.py").eligible_feed(feed, delivery)
    return feed.groupby("SETT_DATE").neso_total.sum().rename_axis("date").rename("neso_daily_cost_gbp").reset_index()


def check_snapshot(x: dict, day: pd.Timestamp) -> None:
    captured, cutoff = pd.Timestamp(x["captured_at_utc"]), pd.Timestamp(x["cutoff_utc"])
    if captured.tzinfo is None or cutoff.tzinfo is None:
        raise ValueError(f"Snapshot {day.date()} has a timestamp without a zone")
    if pd.Timestamp(x["delivery_date"]) != day or cutoff != cutoff_utc(day) or captured >= cutoff:
        raise ValueError(f"Snapshot {day.date()} is not a pre-midnight capture for its own delivery day")


def build_history(dev: pd.DataFrame, snapshot_dir: Path, poll: pd.DataFrame, delivery: pd.Timestamp, features: list, target: str) -> pd.DataFrame:
    dev = dev.copy(); dev["date"] = pd.to_datetime(dev["date"]).dt.normalize()
    latest = delivery.normalize() - pd.Timedelta(days=EMBARGO)
    dev = dev[dev["date"] <= latest]
    labels = daily_labels(poll, delivery).set_index("date")[target]
    first = dev["date"].max() + pd.Timedelta(days=1)
    rows = []
    for f in sorted(snapshot_dir.glob("*/snapshot.json")):
        d = pd.Timestamp(f.parent.name)
        if d <= dev["date"].max() or d > latest or d not in labels.index:
            continue
        x = json.loads(f.read_text(encoding="utf-8"))
        check_snapshot(x, d)
        rows.append({"date": d, **{k: x[k] for k in features}, target: float(labels[d])})
    if first <= latest and not rows:
        raise ValueError(f"No labelled snapshot from {first.date()} to {latest.date()}: check the poll for a missing year")
    missing = [str(d.date()) for d in labels.loc[first:latest].index.difference([r["date"] for r in rows])]
    if missing:
        print("labelled days without a snapshot:", ", ".join(missing))
    return pd.concat([dev, pd.DataFrame(rows)], ignore_index=True).sort_values("date").reset_index(drop=True)


def check_training_window(record: dict, slack_days: int = 3, latest_available=None) -> str | None:
    """Return a problem description when a record breaks the fixed embargo or its training labels are stale.

    The embargo date is a limit, not proof that a label existed. Pass latest_available (the newest complete label in the
    admissible poll) to measure staleness against what could have been used.
    """
    delivery = pd.Timestamp(record["delivery_date"]); end = pd.Timestamp(record["training_label_end"])
    if pd.isna(delivery) or pd.isna(end):
        return "delivery_date or training_label_end is missing"
    newest_allowed = delivery - pd.Timedelta(days=EMBARGO)
    if end > newest_allowed:
        return f"training_label_end {end.date()} is inside the embargo (newest allowed {newest_allowed.date()})"
    if record.get("label_embargo_days", EMBARGO) != EMBARGO:
        return f"label_embargo_days {record['label_embargo_days']} differs from the fixed {EMBARGO}"
    reference, reason = newest_allowed, "the protocol allows"
    if latest_available is not None and pd.Timestamp(latest_available) < newest_allowed:
        reference, reason = pd.Timestamp(latest_available), "the latest available complete label"
        if end > reference:
            return f"training_label_end {end.date()} is after the latest available complete label {reference.date()}"
    if (reference - end).days > slack_days:
        return f"training_label_end {end.date()} is {(reference - end).days} days older than {reason}"
    return None


def main(delivery_date: str, out: Path):
    p = _load("244_write_prospective_clean_forecast.py"); delivery = pd.Timestamp(delivery_date)
    poll = pd.read_parquet(select_poll(POLLS, delivery))
    h = build_history(pd.read_parquet(PROC / "clean_daily_development_features.parquet"), SNAPSHOTS, poll, delivery, p.FEATURES, p.TARGET)
    if out.exists():
        raise FileExistsError("Refusing to overwrite a training history")
    h.to_parquet(out); print(out, len(h), h.date.max().date())


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("--delivery-date", required=True); a.add_argument("--out", type=Path, required=True)
    main(a.parse_args().delivery_date, a.parse_args().out)
