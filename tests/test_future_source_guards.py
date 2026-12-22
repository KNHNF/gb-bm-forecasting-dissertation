"""Synthetic checks for A2 and A3. No network and no saved outcome."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("guards", Path(__file__).resolve().parents[1] / "src/294_future_source_guards.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
target, shadow = g.load(14), g.load(282)
DAYS = [("2026-03-29", 46), ("2026-11-08", 48), ("2026-10-25", 50)]


def costs(day, ids):
    frame = pd.DataFrame({"SETT_DATE": day, "SETT_PERIOD": list(ids), "fy": "x", **{c: 1.0 for c in target.COMPONENTS}})
    return frame.assign(neso_total=6.0)


@pytest.mark.parametrize("day,n", DAYS)
def test_target_needs_every_london_period(day, n):
    after = pd.Timestamp(day) + shadow.DAY
    daily = g.strict_daily_target(costs(day, range(1, n + 1)), after)
    assert daily.is_complete_settlement_day.tolist() == [True] and daily.neso_daily_cost_gbp.tolist() == [6.0 * n]
    for ids in (range(1, n), range(3, n + 1), [*range(1, n), n + 1], [*range(1, n), n - 0.5], range(1, 47) if n > 46 else range(1, 49)):
        assert not g.strict_daily_target(costs(day, ids), after).is_complete_settlement_day.any()
    with pytest.raises(ValueError, match="duplicate"):
        g.strict_daily_target(costs(day, [*range(1, n + 1), n]), after)


def test_target_rejects_a_missing_component():
    frame = costs("2026-11-08", range(1, 49))
    frame.loc[0, ["Constraints", "neso_total"]] = [np.nan, 5.0]
    assert target.build_daily_target(frame).is_complete_settlement_day.all()
    assert not g.strict_daily_target(frame, "2026-11-09").is_complete_settlement_day.any()


def test_b2_input_drops_the_short_day():
    feed = pd.concat([costs(str(d.date()), range(1, 49)) for d in pd.date_range("2026-11-01", "2026-11-13")])
    feed = feed[~((feed.SETT_DATE == "2026-11-08") & feed.SETT_PERIOD.isin([4, 10]))]
    history = pd.DataFrame({"date": pd.date_range("2026-09-01", periods=30), shadow.base.TARGET: 1.0, "day_of_week": 0,
                            **dict.fromkeys(shadow.base.PHYS, np.nan)})
    pairs = pd.DataFrame({"date": pd.to_datetime([]), "proxy_d3": [], shadow.base.TARGET: []})
    def dates(periods):
        return shadow.base.baselines("2026-11-19", history, periods, pairs, None, {})[1]["b2_dates"]
    assert "2026-11-08" in dates(feed)
    assert "2026-11-08" not in dates(shadow.eligible_feed(feed, pd.Timestamp("2026-11-19")))


@pytest.mark.parametrize("source,n", DAYS)
def test_proxy_checks_both_sides(tmp_path, monkeypatch, source, n):
    monkeypatch.setattr(shadow.base, "RAW", tmp_path)
    day = pd.Timestamp(source) + 3 * shadow.DAY
    path = tmp_path / str(day.date()) / "baseline_inputs" / "elexon_proxy_d3.json"
    path.parent.mkdir(parents=True)
    def proxy(offer, bid):
        path.write_text(json.dumps({"settlement_date": source, "ebocf_offer_sp": offer, "ebocf_bid_sp": bid, "ebocf_offer_gbp": 1.0,
                                    "ebocf_bid_gbp": 2.0, "disbsad_cost_gbp": 3.0, "ebocf_max_created_utc": "2026-01-01T00:00Z"}))
        return shadow.proxy(day, {"created_at_utc": "2026-12-01T00:00Z", "inputs": {"elexon_proxy_d3": {"sha256": shadow.model.sha(path)}}})
    assert proxy(n, n) == 6.0
    assert proxy(n - 1, n) is None and proxy(n, n - 1) is None and proxy(n + 1, n) is None


def test_proxy_source_counts_periods_once_across_units(monkeypatch):
    elexon = g.load(207)
    rows = [{"settlementPeriod": p, "bmUnit": u, "totalCashflow": 1.0, "createdDateTime": "x"} for p in range(1, 49) for u in "AB"]
    monkeypatch.setattr(elexon, "http_get", lambda url: json.dumps({"data": rows if "cashflows" in url else []}))
    record = elexon.fetch_day(pd.Timestamp("2026-11-08"))
    assert record["ebocf_offer_sp"] == 48 and record["ebocf_offer_rows"] == 96 and record["ebocf_offer_gbp"] == 96


def generation(day, n):
    return pd.DataFrame([{"psrType": f, "settlementPeriod": p, "quantity": 5.0} for f in g.FUELS for p in range(1, n + 1)])


@pytest.mark.parametrize("day,n", [("2023-09-15", 48), *DAYS])
def test_each_generation_fuel_needs_every_period(day, n):
    rows = generation(day, n)
    g.check_generation_periods(rows, day)
    for fuel in g.FUELS:
        mine = rows.psrType == fuel
        for bad in (rows[~(mine & rows.settlementPeriod.isin([1, 2]))], pd.concat([rows, rows[mine].tail(1)]), rows[~mine]):
            with pytest.raises(ValueError, match=fuel):
                g.check_generation_periods(bad, day)
        with pytest.raises(ValueError, match="non-finite"):
            g.check_generation_periods(rows.assign(quantity=rows.quantity.mask(mine & (rows.settlementPeriod == 7), np.inf)), day)


def holidays(total=0.5):
    rows = [("A", 0.25, 1), ("B", 0.25, 1), ("C", 0.5, 0)] + ([("Total", 1.0, total)] if total is not None else [])
    return pd.DataFrame(rows, columns=["Local_Authority", "Multiplier", "School_Holiday"]).assign(Date="2026-10-21")


def test_holiday_total_is_not_added():
    assert g.load(200).national_share(holidays()).school_holiday_share.tolist() == [1.0]
    assert g.holiday_share(holidays(), "2026-10-21", "ABC") == 0.5
    assert g.holiday_share(holidays(None), "2026-10-21", "ABC") == 0.5
    all_out = holidays(1.0).assign(School_Holiday=1)
    assert g.load(200).national_share(all_out).school_holiday_share.tolist() == [2.0]
    assert g.holiday_share(all_out, "2026-10-21", "ABC") == 1.0


@pytest.mark.parametrize("rows,match", [
    (holidays().iloc[1:], "coverage"),
    (pd.concat([holidays(), holidays().head(1)]), "Repeated"),
    (holidays(0.9), "disagrees"),
    (holidays().assign(School_Holiday="x"), "Non-numeric"),
    (holidays(None).assign(Multiplier=0.7, School_Holiday=1), "outside"),
    (holidays(None).assign(Multiplier=0.2), "sum to 1"),
])
def test_holiday_faults(rows, match):
    with pytest.raises(ValueError, match=match):
        g.holiday_share(rows, "2026-10-21", "ABC")


def test_unknown_date_is_not_zero():
    gap = [("2024-06-10", "2024-06-26")]
    assert g.holiday_share(holidays(), "2024-06-12", "ABC", gap) == 0.0
    with pytest.raises(ValueError, match="absent"):
        g.holiday_share(holidays(), "2024-06-27", "ABC", gap)


def pages(n, cap, break_at=None, repeat=False, totals=None):
    def read(offset, limit):
        ids = range(offset, min(offset + min(cap, limit), break_at if break_at is not None else n))
        return {"total": next(totals) if totals else n, "records": [{"_id": 0 if repeat else i} for i in ids]}
    return read


def test_paging_survives_a_server_cap():
    assert len(g.read_all(pages(72_243, 32_000))) == 72_243
    assert len(g.read_all(pages(45_000, 10_000), limit=20_000)) == 45_000
    assert g.read_all(pages(0, 10)) == []


@pytest.mark.parametrize("read,match", [
    (pages(100, 40, break_at=80), "stopped at 80"),
    (pages(100, 40, repeat=True), "Repeated"),
    (pages(100, 40, totals=iter([100, 101])), "changed"),
])
def test_paging_faults(read, match):
    with pytest.raises(ValueError, match=match):
        g.read_all(read)
