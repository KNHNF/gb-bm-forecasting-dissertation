"""Second, independently-implemented check on the seasonality finding,
using the `ruptures` library (Truong, Oudre and Vayatis 2020), per the
`research-rigor` skill's own stated preference for a library
implementation over a hand-rolled one where one exists.

Context: src/71's sup-Welch-t test (a single best-split test) found an
apparent break in daily forecast loss around 12-18 October 2024. src/74
showed this does not survive removing a fitted monthly seasonal
component, and that the raw daily loss oscillates roughly annually
(highest in autumn/winter). Those two scripts already answer the
question with one method (sup-Welch-t) run twice, on raw and
deseasonalised series. This script asks the same question with a
DIFFERENT algorithm family entirely: PELT (Pruned Exact Linear Time)
multiple change-point detection, which does not assume there is exactly
one break, and does not use the same test statistic.

If the raw series genuinely has one real structural break, PELT should
find a small number of breakpoints, one near the sup-Welch-t date. If
the raw series is actually seasonal, PELT should instead find MANY
breakpoints, roughly evenly spaced across the observed autumn/winter and
spring/summer transitions every year, which is a materially different
and more informative signature than a single-break test can show.

Outputs:
  results/102_ruptures_breakpoints_raw.csv
  results/102_ruptures_breakpoints_deseasonalised.csv
  results/102_ruptures_summary.md
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

_spec71 = importlib.util.spec_from_file_location(
    "regime_break", Path(__file__).parent / "71_regime_break_test.py")
rb = importlib.util.module_from_spec(_spec71)
_spec71.loader.exec_module(rb)

_spec74 = importlib.util.spec_from_file_location(
    "regime_break_deseasonalised", Path(__file__).parent / "74_regime_break_deseasonalised.py")
rbd = importlib.util.module_from_spec(_spec74)
_spec74.loader.exec_module(rbd)

# PELT penalty via BIC-style scaling (rpt's own recommended default for
# the l2 cost model): pen = sigma^2 * log(n), sigma estimated from the
# series itself. Not hand-tuned to produce a particular answer.


def detect_breakpoints(series: np.ndarray) -> list[int]:
    sigma = np.std(np.diff(series))
    n = len(series)
    penalty = (sigma ** 2) * np.log(n)
    algo = rpt.Pelt(model="l2", min_size=14, jump=1).fit(series)
    breakpoints = algo.predict(pen=penalty)
    return breakpoints[:-1]  # rpt appends len(series) as a sentinel, drop it


def month_of(dates: pd.DatetimeIndex, idx: int) -> str:
    return str(dates[idx].month)


def run(horizon: int = 48):
    daily, models = rb.daily_loss_series(horizon)
    dates = daily.index

    raw_rows, ds_rows = [], []
    for m in models:
        loss = daily[f"loss_{m}"].to_numpy()
        residual, month_means = rbd.deseasonalise(dates, loss)

        bp_raw = detect_breakpoints(loss)
        bp_ds = detect_breakpoints(residual)

        for i, idx in enumerate(bp_raw):
            raw_rows.append({"model": m, "breakpoint_index": i, "date": dates[idx].date(),
                              "month": dates[idx].month})
        for i, idx in enumerate(bp_ds):
            ds_rows.append({"model": m, "breakpoint_index": i, "date": dates[idx].date(),
                             "month": dates[idx].month})

        print(f"{m:5s}: raw series {len(bp_raw)} breakpoints, "
              f"deseasonalised series {len(bp_ds)} breakpoints")

    raw_out = pd.DataFrame(raw_rows)
    ds_out = pd.DataFrame(ds_rows)
    raw_out.to_csv(RESULTS / "102_ruptures_breakpoints_raw.csv", index=False)
    ds_out.to_csv(RESULTS / "102_ruptures_breakpoints_deseasonalised.csv", index=False)

    # Seasonal signature check: do raw breakpoints cluster around the
    # autumn/winter <-> spring/summer transition months (Mar/Apr and
    # Sep/Oct/Nov), consistent with a recurring seasonal cycle rather
    # than one isolated event.
    transition_months = {3, 4, 9, 10, 11}
    raw_transition_share = (
        raw_out["month"].isin(transition_months).mean() if len(raw_out) else float("nan")
    )

    summary_lines = [
        f"PELT change-point detection (ruptures, l2 cost, BIC-style penalty), "
        f"a second, independently-implemented method from src/71 and src/74's "
        f"sup-Welch-t test.",
        "",
        f"Raw daily loss: {len(raw_out)} total breakpoints across {len(models)} models "
        f"({raw_out.groupby('model').size().to_dict() if len(raw_out) else {}}).",
        f"Deseasonalised daily loss: {len(ds_out)} total breakpoints across {len(models)} "
        f"models ({ds_out.groupby('model').size().to_dict() if len(ds_out) else {}}).",
        f"Share of raw breakpoints falling in a seasonal-transition month "
        f"(Mar/Apr/Sep/Oct/Nov): {raw_transition_share:.1%}" if len(raw_out) else
        "No raw breakpoints detected.",
        "",
        "Reading: PELT does not assume a single break exists, unlike src/71's "
        "sup-Welch-t test. If it finds MANY breakpoints in the raw series "
        "concentrated in seasonal-transition months, and MATERIALLY FEWER in the "
        "deseasonalised residual, this independently corroborates the "
        "src/74 finding (recurring annual cycle, not a one-time structural "
        "break) with a different algorithm entirely, not just a rerun of the "
        "same test.",
    ]
    summary_path = RESULTS / "102_ruptures_summary.md"
    summary_path.write_text("\n".join(summary_lines))
    print("\n".join(summary_lines))
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    run()
