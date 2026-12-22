"""Replay a pre-delivery cost warning using only the locked development predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
END = pd.Timestamp("2025-09-27")
WINDOW = 120
LAG = pd.Timedelta(days=15)


def issue(day, forecast, costs):
    """Use only observations at least 15 calendar days old. Availability is assumed."""
    if day > END or not np.isfinite(forecast):
        raise ValueError("Outside development or invalid forecast")
    history = costs.loc[:day - LAG].tail(WINDOW)
    if len(history) < WINDOW:
        return None
    threshold = history.quantile(0.90)
    return {
        "date": day, "last_label": history.index[-1], "threshold_gbp": threshold,
        "forecast_gbp": forecast, "warning": forecast > threshold,
        "persistence": history.iloc[-1] > threshold,
    }


def replay(frame):
    data = frame.set_index("date", verify_integrity=True).sort_index()
    if data.empty or data.index.hasnans or data.index.max() > END:
        raise ValueError("Expected development dates only")
    if not np.isfinite(data[["actual_gbp", "nested"]]).all().all():
        raise ValueError("Missing or invalid development values")
    costs = data.actual_gbp
    rows = [r for day, forecast in data.nested.items() if (r := issue(day, forecast, costs))]
    if not rows:
        raise ValueError("Insufficient history")
    out = pd.DataFrame(rows)
    out["actual_gbp"] = out.date.map(costs)
    out["event"] = out.actual_gbp > out.threshold_gbp
    return out


def metrics(events, alerts):
    hits = int((events & alerts).sum())
    false = int((~events & alerts).sum())
    missed = int((events & ~alerts).sum())
    n = len(events)
    return {
        "hits": hits, "false_alarms": false, "misses": missed,
        "correct_negatives": n - hits - false - missed,
        "precision": hits / (hits + false) if hits + false else None,
        "recall": hits / (hits + missed) if hits + missed else None,
    }


def load_development():
    source = RESULTS / "265_nested_predictions.parquet"
    manifest = json.loads((RESULTS / "265_nested_manifest.json").read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != manifest["predictions_sha256"]:
        raise ValueError("Unexpected development input hash")
    frame = pd.read_parquet(source, columns=["date", "actual_gbp", "nested"])
    return frame


def show(day, frame, reveal=False):
    costs = frame.set_index("date", verify_integrity=True).sort_index()
    if day > END or day not in costs.index:
        raise ValueError("Choose a matched development date through 2025-09-27")
    row = issue(day, costs.at[day, "nested"], costs.actual_gbp)
    if row is None:
        raise ValueError("Insufficient history for this date")
    print(f"Development replay | {day.date()} | last label {row['last_label'].date()}")
    print(f"Forecast GBP {row['forecast_gbp']/1e6:.3f}m | threshold GBP {row['threshold_gbp']/1e6:.3f}m")
    print("WARNING" if row["warning"] else "NO WARNING")
    if reveal:
        actual = costs.at[day, "actual_gbp"]
        event = actual > row["threshold_gbp"]
        result = ("hit" if event else "false alarm") if row["warning"] else ("miss" if event else "correct negative")
        print(f"Observed GBP {actual/1e6:.3f}m | {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=pd.Timestamp)
    parser.add_argument("--reveal", action="store_true")
    args = parser.parse_args()
    if args.reveal and args.date is None:
        parser.error("--reveal needs --date")
    frame = load_development()
    if args.date is not None:
        try:
            return show(args.date, frame, args.reveal)
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
    out = replay(frame)
    print(f"Development only | {len(out)} scored | {len(frame)-len(out)} warm-up")
    print(f"{out.date.min().date()} to {out.date.max().date()} | {out.event.sum()} high-cost days")
    for name in ["warning", "persistence"]:
        print(name, json.dumps(metrics(out.event, out[name])))
    return out


if __name__ == "__main__":
    main()
