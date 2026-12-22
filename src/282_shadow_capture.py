"""Parallel pre-midnight capture. No scoring or writes to the original stream."""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
HOME = Path(__file__).resolve().parent
DAY = pd.Timedelta(days=1)


def load(number):
    path, = (ROOT / "src").glob(f"{number}_*.py")
    spec = importlib.util.spec_from_file_location(f"source{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model, verify, base = map(load, (244, 269, 271))


def periods(day):
    return int((base.cutoff(day + DAY) - base.cutoff(day)) / pd.Timedelta(minutes=30))


def eligible_feed(feed, delivery):
    feed = feed.copy()
    feed["SETT_DATE"] = pd.to_datetime(feed.SETT_DATE)
    feed = feed[(feed.SETT_DATE < delivery) & (feed.SETT_DATE == feed.SETT_DATE.dt.normalize())]
    valid = feed.groupby("SETT_DATE").SETT_PERIOD.agg(["size", "nunique", "min", "max"])
    expected = pd.Series([periods(d) for d in valid.index], index=valid.index)
    good = (valid["size"] == expected)
    good &= (valid["nunique"] == expected) & (valid["min"] == 1) & (valid["max"] == expected)
    bad = (feed.SETT_PERIOD % 1 != 0) | ~feed.neso_total.map(math.isfinite)
    dates = valid.index[good].difference(feed.loc[bad, "SETT_DATE"])
    return feed[feed.SETT_DATE.isin(dates)]


def proxy(day, record):
    entry = record["inputs"].get("elexon_proxy_d3", {})
    if "sha256" not in entry:
        return None
    path = base.RAW / str(day.date()) / "baseline_inputs/elexon_proxy_d3.json"
    if model.sha(path) != entry["sha256"]:
        raise ValueError("proxy hash mismatch")
    data = json.loads(path.read_bytes())
    source = day - 3 * DAY
    if data["settlement_date"] != str(source.date()):
        raise ValueError("wrong D-3 proxy")
    if any(data[f"ebocf_{side}_sp"] != periods(source) for side in ("bid", "offer")):
        return None
    if not data.get("ebocf_max_created_utc") or pd.to_datetime(data["ebocf_max_created_utc"], utc=True) > pd.Timestamp(record["created_at_utc"]):
        return None
    value = sum(data[k] for k in ["ebocf_offer_gbp", "ebocf_bid_gbp", "disbsad_cost_gbp"])
    return value if math.isfinite(value) else None


def evidence(day, now):
    date = str(day.date())
    snapshot, stamp, cutoff = model.load_snapshot(base.SNAP / date / "snapshot.json")
    record = json.loads((base.RESULTS / f"271_prospective_baselines_{date}.json").read_bytes())
    if stamp != day or cutoff != base.cutoff(day) or record["delivery_date"] != date:
        raise ValueError("delivery mismatch")
    if not pd.Timestamp(snapshot["captured_at_utc"]) <= pd.Timestamp(record["created_at_utc"]) <= now or pd.Timestamp(record["created_at_utc"]) >= cutoff:
        raise ValueError("invalid capture time")
    if not all(ok for _, ok, _ in verify.verify(date)):
        raise ValueError("original evidence failed")
    if record["provenance"]["candidate_forecast_sha256"] != model.sha(base.RESULTS / f"244_prospective_clean_forecast_{date}.json"):
        raise ValueError("baseline link failed")
    return snapshot, record


def extend(dev, feed, delivery, now):
    end = delivery - 15 * DAY
    start = dev.date.max() + DAY
    labels = feed.groupby("SETT_DATE").neso_total.sum()
    rows, proxies, excluded = [], [], {}
    for d in pd.date_range(start, end):
        key = str(d.date())
        if d not in labels:
            excluded[key] = "absent or incomplete label"
        elif not (base.SNAP / key / "snapshot.json").is_file():
            excluded[key] = "missing snapshot"
        else:
            snap, rec = evidence(d, now)
            values = {k: float(snap[k]) for k in model.FEATURES}
            if not all(map(math.isfinite, values.values())):
                raise ValueError("nonfinite feature")
            rows.append({"date": d, **values, base.TARGET: labels[d]})
            proxies.append({"date": d, "proxy_d3": proxy(d, rec)})
    history = pd.concat([dev, pd.DataFrame(rows)], ignore_index=True)
    if history.date.duplicated().any() or history.date.max() > end:
        raise ValueError("duplicate or embargo breach")
    available = labels.loc[start:end]
    expected = set(available.index) - {pd.Timestamp(d) for d, reason in excluded.items() if reason == "missing snapshot"}
    if set(history.loc[history.date >= start, "date"]) != expected:
        raise ValueError("eligible history gap")
    return history, pd.DataFrame(proxies, columns=["date", "proxy_d3"]), excluded, available.index.max()


def check_fit(history, delivery, rows, last):
    usable = history.dropna(subset=model.FEATURES + [base.TARGET])
    if len(usable) != rows or usable.date.max() != pd.Timestamp(last) or pd.Timestamp(last) > delivery - 15 * DAY:
        raise ValueError("training window mismatch")


def capture(day, now):
    cutoff = base.cutoff(day)
    if not cutoff - pd.Timedelta(minutes=10) <= now < cutoff:
        raise ValueError("outside capture window")
    snap, record = evidence(day, now)
    path = base.RAW / str(day.date()) / "baseline_inputs/neso_daily_cost_feed.csv"
    sha = model.sha(path)
    if sha != record["inputs"]["neso_feed"]["sha256"]:
        raise ValueError("feed hash mismatch")
    raw = pd.read_csv(path, usecols=["SETT_DATE", "SETT_PERIOD", "neso_total"])
    feed = eligible_feed(raw, day)
    dev = pd.read_parquet(base.PROC / "clean_daily_development_features.parquet")
    dev["date"] = pd.to_datetime(dev.date).dt.normalize()
    history, extra, excluded, latest = extend(dev, feed, day, now)
    if len(history) <= len(dev):
        raise ValueError("no verified history extension")
    pairs = pd.read_parquet(base.EXT / "elexon_bm_cost.parquet", columns=["delivery_date", "d3_elexon_bm_cost_gbp"])
    pairs.columns = ["date", "proxy_d3"]
    pairs["date"] = pd.to_datetime(pairs.date).dt.normalize()
    pairs = pd.concat([pairs[pairs.date <= dev.date.max()], extra], ignore_index=True)
    pairs = pairs.merge(history[["date", base.TARGET]], on="date", validate="one_to_one").dropna()
    predictions, rows, last = model.forecast(snap, history, day)
    check_fit(history, day, rows, last)
    arms, info, errors = base.baselines(day, history, feed, pairs, proxy(day, record), snap)
    created = pd.Timestamp.now(tz="UTC")
    if len(info.get("b2_dates", [])) != 7 or any(not math.isfinite(v) for v in predictions.values()):
        raise ValueError("insufficient complete days or invalid forecasts")
    if created >= cutoff:
        raise ValueError("missed cutoff")
    return dict(version="shadow-v1", delivery_date=str(day.date()), cutoff_utc=cutoff.isoformat(),
                created_at_utc=created.isoformat(), training_rows=rows, training_label_end=last,
                latest_complete_eligible=str(latest.date()), embargo_limit=str((day-15*DAY).date()),
                excluded=excluded, models=predictions, arms=arms, b2_dates=info.get("b2_dates"),
                proxy_end=str(pairs.date.max().date()), baseline_errors=sorted(errors),
                feed_sha256=sha, snapshot_sha256=model.sha(base.SNAP / str(day.date()) / "snapshot.json"),
                code_sha256=model.sha(Path(__file__)), dependency_hashes=dependencies())


def dependencies():
    return {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for m in (model, verify, base)}


def needs_alert(result):
    end, latest = pd.Timestamp(result["training_label_end"]), pd.Timestamp(result["latest_complete_eligible"])
    gap = pd.date_range(end + DAY, latest, freq="D")
    explained = all(result["excluded"].get(str(d.date())) == "missing snapshot" for d in gap)
    return bool(result["baseline_errors"] or result["proxy_end"] != result["training_label_end"]
                or any(a["fallback"] for a in result["arms"].values()) or not explained)


def main():
    now = pd.Timestamp.now(tz="UTC")
    local = now.tz_convert("Europe/London")
    if local.hour != 23 or not 50 <= local.minute <= 58:
        return
    day = pd.Timestamp(local.date()) + DAY
    out = HOME / f"shadow_{day.date()}.json"
    if out.exists():
        return
    try:
        result = capture(day, now)
        payload = json.dumps(result, allow_nan=False, indent=2)
        with out.open("x") as stream:
            stream.write(payload)
        print(day.date(), "saved", result["training_label_end"], result["training_rows"])
        if needs_alert(result):
            print("ALERT", day.date(), "unexplained label gap, proxy gap, baseline error or fallback")
    except Exception as error:
        print("ALERT" if local.minute >= 58 else "retry", day.date(), type(error).__name__, str(error)[:120])
        sys.exit(1)


if __name__ == "__main__":
    main()
