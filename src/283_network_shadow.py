"""Independent network experiment. Run from the gb-bm repository root."""
import csv
import hashlib
import io
import json
import runpy
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HOME = Path(__file__).resolve().parent
SHADOW = Path.home() / "gb-bm-shadow-v1"
MODEL = runpy.run_path("src/244_write_prospective_clean_forecast.py")
FEATURES, TARGET = MODEL["FEATURES"], MODEL["TARGET"]
URL = "https://api.neso.energy/dataset/cf3cbc92-2d5d-4c2b-bd29-e11a21070b26/resource/38a18ec1-9e40-465d-93fb-301e80fd1352/download/day-ahead-constraints-limits-and-flow-output-v1.5.csv"
GROUPS = ("SCOTEX", "FLOWSTH")
END = pd.Timestamp("2025-09-27")
DAY = pd.Timedelta(days=1)
ZONE = "Europe/London"
SEED = HOME / "development_network.csv"
RAW = Path("data/raw")
DEV = Path("data/processed/clean_daily_development_features.parquet")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def save(path, obj):
    write(path, json.dumps(obj, allow_nan=False, indent=2).encode())


def midnight(d):
    return d.tz_localize(ZONE).tz_convert("UTC")


def slots(d):
    return pd.date_range(midnight(d), midnight(d + DAY), freq="30min", inclusive="left").tz_convert(ZONE).tz_localize(None)


def parse(raw):
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    df.rename(columns={"Date (GMT/BST)": "Date_ Time GMT_BST", "Flow (MW)": "Flow_MW", "Limit (MW)": "Limit_MW"}, inplace=True)
    df = df.loc[df["Constraint Group"].isin(GROUPS), ["Constraint Group", "Date_ Time GMT_BST", "Limit_MW", "Flow_MW"]].copy()
    df.columns = ["group", "time", "limit", "flow"]
    df["time"] = pd.to_datetime(df.time, format="ISO8601", errors="raise")
    for col in ["limit", "flow"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def features(df, day):
    expected = slots(day).sort_values()
    out = {}
    for group in GROUPS:
        part = df[df.group == group]
        if not pd.DatetimeIndex(part.time).sort_values().equals(expected):
            raise ValueError("missing or repeated boundary interval")
        if not np.isfinite(part[["limit", "flow"]].to_numpy()).all() or (part.limit <= 0).any():
            raise ValueError("invalid flow or limit")
        ratio = part.flow.abs() / part.limit
        out.update({group + "_mean_limit": float(part.limit.mean()),
                    group + "_mean_flow": float(part.flow.mean()),
                    group + "_peak_abs_flow": float(part.flow.abs().max()),
                    group + "_peak_ratio": float(ratio.max()),
                    group + "_share_ge90": float((ratio >= .9).mean())})
    return out


def development():
    meta = json.loads((HOME / "seed.json").read_bytes())
    if digest(SEED.read_bytes()) != meta["sha256"]:
        raise ValueError("development hash mismatch")
    network = pd.read_csv(SEED, parse_dates=["date"])
    dev = pd.read_parquet(DEV, columns=["date", TARGET, *FEATURES],
                          filters=[("date", "<=", END.to_pydatetime()), ("date", ">=", pd.Timestamp("2023-01-01").to_pydatetime())])
    dev["date"] = pd.to_datetime(dev.date).dt.normalize()
    train = dev.merge(network, on="date", validate="one_to_one").dropna()
    if len(train) < 365 or train.date.max() > END:
        raise ValueError("insufficient development history")
    return train, list(network.columns[1:])


def download():
    with urllib.request.urlopen(URL, timeout=35) as response:
        raw = response.read(80_000_001)
    if len(raw) > 80_000_000:
        raise ValueError("unexpected file size")
    return parse(raw), {"url": URL, "source_sha256": digest(raw), "received_utc": pd.Timestamp.now(tz="UTC").isoformat()}


def seed():
    df, meta = download()
    rows = []
    for day, part in df[df.time < END + DAY].groupby(df.time.dt.normalize()):
        try:
            rows.append({"date": day, **features(part, day)})
        except ValueError:
            continue
    if len(rows) < 365:
        raise ValueError("insufficient complete network dates")
    data = pd.DataFrame(rows).to_csv(index=False).encode()
    write(SEED, data)
    save(HOME / "seed.json", dict(meta, sha256=digest(data), scope="retrospective training only, issue times unknown"))
    train, extra = development()
    print("complete boundaries", len(rows), "matched development", len(train), "end", train.date.max().date(), "features", len(extra))


def collect(day):
    df, meta = download()
    part = df[df.time.dt.normalize() == day]
    if part.empty:
        print("unavailable", day.date(), "latest", df.time.max().date())
        return
    values = features(part, day)
    if pd.Timestamp.now(tz="UTC") >= midnight(day):
        raise ValueError("late network capture")
    save(HOME / f"network_{day.date()}_{pd.Timestamp(meta['received_utc']):%H%M%S}.json",
         dict(meta, delivery_date=str(day.date()), inputs=values, records=json.loads(part.to_json(orient="records", date_format="iso", double_precision=15))))
    print("captured", day.date(), len(part))


def inputs(day, now):
    date = str(day.date())
    early = [p for p in HOME.glob(f"network_{date}_*.json") if pd.Timestamp(json.loads(p.read_bytes())["received_utc"]) < now]
    if not early:
        raise ValueError("no network capture")
    path = max(early)
    data = json.loads(path.read_bytes())
    if data["delivery_date"] != date or not midnight(day-DAY) <= pd.Timestamp(data["received_utc"]) < midnight(day):
        raise ValueError("invalid network time")
    frame = pd.DataFrame(data["records"])
    frame["time"] = pd.to_datetime(frame.time)
    values = features(frame, day)
    prior = SHADOW / f"shadow_{date}.json"
    record = json.loads(prior.read_bytes())
    snapfile = RAW / "prospective_clean_snapshots" / date / "snapshot.json"
    snap, stamp, cutoff = MODEL["load_snapshot"](snapfile)
    if stamp != day or cutoff != midnight(day) or record["delivery_date"] != date or record["snapshot_sha256"] != digest(snapfile.read_bytes()):
        raise ValueError("snapshot link mismatch")
    if not pd.Timestamp(snap["captured_at_utc"]) <= pd.Timestamp(record["created_at_utc"]) <= now < cutoff:
        raise ValueError("invalid issue time")
    return {**{k: snap[k] for k in FEATURES}, **values}, record, path


def extend(train, day, feed):
    limit = day - 15*DAY
    additions = []
    for file in sorted(HOME.glob("forecast_????-??-??.json")):
        d = pd.Timestamp(file.stem[9:])
        if d > limit or d <= END:
            continue
        record = json.loads(file.read_bytes())
        if record["delivery_date"] != str(d.date()) or pd.Timestamp(record["issued_utc"]) >= midnight(d):
            raise ValueError("historical issue time mismatch")
        group = feed[feed.SETT_DATE == d]
        if sorted(group.SETT_PERIOD) != list(range(1, len(slots(d))+1)) or not np.isfinite(group.neso_total.astype(float)).all():
            continue
        additions.append(dict(record["inputs"], date=d, **{TARGET: float(group.neso_total.sum())}))
    result = pd.concat([train, pd.DataFrame(additions)], ignore_index=True)
    if result.date.max() > limit or result.date.duplicated().any():
        raise ValueError("embargo or duplicate violation")
    return result


def predict(train, row, extra):
    forecasts = {}
    for name, cols in [("control", FEATURES), ("network", FEATURES + extra)]:
        fit = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
        fit.fit(train[cols], train[TARGET])
        forecasts[name] = float(fit.predict(pd.DataFrame([row])[cols])[0])
    return forecasts


def forecast(day, now):
    out = HOME / f"forecast_{day.date()}.json"
    if out.exists():
        return
    row, shadow, network = inputs(day, now)
    train, extra = development()
    feedfile = RAW / "prospective_clean_source_payloads" / str(day.date()) / "baseline_inputs/neso_daily_cost_feed.csv"
    if digest(feedfile.read_bytes()) != shadow["feed_sha256"]:
        raise ValueError("training feed mismatch")
    eligible = {p.stem[9:] for p in HOME.glob("forecast_????-??-??.json") if END < pd.Timestamp(p.stem[9:]) <= day - 15*DAY}
    rows = []
    if eligible:
        with feedfile.open(encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                if item["SETT_DATE"][:10] in eligible:
                    rows.append((pd.Timestamp(item["SETT_DATE"]), float(item["SETT_PERIOD"]), float(item["neso_total"] or "nan")))
    feed = pd.DataFrame(rows, columns=["SETT_DATE", "SETT_PERIOD", "neso_total"])
    train = extend(train, day, feed)
    values = predict(train, row, extra)
    issued = pd.Timestamp.now(tz="UTC")
    if issued >= midnight(day):
        raise ValueError("late forecast")
    save(out, dict(delivery_date=str(day.date()), issued_utc=issued.isoformat(), version="network-v1",
                   inputs=row, forecasts=values, training_rows=len(train), training_end=str(train.date.max().date()),
                   dates=[str(d.date()) for d in train.date], code_sha256=digest(Path(__file__).read_bytes()),
                   network_file=network.name, network_sha256=digest(network.read_bytes()), seed_sha256=digest(SEED.read_bytes()),
                   snapshot_sha256=shadow["snapshot_sha256"], feed_sha256=shadow["feed_sha256"]))
    print("saved", day.date(), len(train), train.date.max().date())


def main(mode):
    now = pd.Timestamp.now(tz="UTC")
    local = now.tz_convert(ZONE)
    day = pd.Timestamp(local.date()) + DAY
    if mode == "seed":
        seed()
    elif mode == "collect" and 12 <= local.hour <= 23 and (local.hour < 23 or local.minute <= 47):
        collect(day)
    elif mode == "forecast" and local.hour == 23 and 52 <= local.minute <= 59:
        try:
            forecast(day, now)
        except (FileNotFoundError, ValueError) as exc:
            print("ALERT" if local.minute == 59 else "waiting", day.date(), str(exc)[:100])
            sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
