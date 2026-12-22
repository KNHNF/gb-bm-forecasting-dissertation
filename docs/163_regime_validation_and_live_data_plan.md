# Regime validation and live-data plan

## Why one year is not enough

A candidate feature can help during one operational regime and fail in another.
The OPMR result shows this directly: it improved in 2024, then worsened in
both 2022 and 2023. A daily feature is not credible because it wins in one
window.

The daily headline model should therefore report error separately for these
pre-defined periods where available:

| Period | Role in interpretation |
| --- | --- |
| 2019 | Pre-COVID reference conditions. |
| 2020 | COVID demand disruption. |
| 2021 | Recovery and changing demand patterns. |
| 2022 | Energy-crisis and high-price conditions. |
| 2023-2024 | Later operational conditions and source-development period. |
| Fixed 2025-2026 holdout | Final untouched evaluation only. |

This is a regime breakdown of a frozen model, not repeated feature selection.
Report MAE, RMSE, interval coverage and the comparison with persistence in each
period. Do not expect one feature to be best everywhere.

## What current OPMR coverage permits

The OPMR source has admissible D-1 records from 13 March 2021. It cannot test
pre-COVID or COVID performance. It has full-year coverage for 2022, 2023, 2024
and 2025. The candidate failed independent checks in 2022 and 2023, so it is
excluded from the daily headline feature set regardless of its 2024 result.

## Live-data route to a useful system

Historic data and live data solve different problems. The daily retrospective
result remains reproducible with its frozen contract. A live trial can capture
signals that public portals do not retain historically.

| Layer | Capture at the cut-off | Purpose | Rule |
| --- | --- | --- | --- |
| Day-ahead briefing | Elexon NDF, FOU2T14D, daily demand, NESO wind and OPMR, calendar fields. | Forecast next-day aggregate cost and interval. | Run at or after 00:00 UTC at the start of delivery day D, store raw payload, issue time, retrieval time and hash. |
| Intraday stress screen | Physical notifications, MEL/MIL, FPN revisions, REMIT notices, system warnings and bid-offer information. | Warn of settlement-period stress or spike risk. | Separate 1-4 hour horizon and separate target. Never call it an h=48 input. |
| External context | Weather forecast run, weather warnings and pre-defined exceptional-event flag. | Explain uncertainty or alert context. | Fixed source and timestamp rule before scoring. No realised weather or hindsight event labels. |

`src/140_capture_wind_snapshot.py` and `src/142_capture_live_context.py` use
the canonical h=48 cut-off: midnight UTC at the start of delivery day D. They
are foundations for a prospective evidence set, not proof of historic
performance.

## Literature method to adopt

- Lago et al. use several years and markets, strong simple benchmarks and
  significance tests. This supports rolling out-of-sample comparison rather
  than a single convenient split.
- Bunn, Inekwe and MacGeehan analyse 2016-2019 GB imbalance prices as regimes
  shaped by demand forecast errors, weather and system effects. It supports
  reporting conditions, not assuming stationarity.
- O'Connor et al. compare model families and training sizes for the Irish
  balancing market, then publish data and models. It supports transparent
  benchmark design rather than chasing one complex model.
- Narajewski separates a 30-minute-before-delivery probabilistic task from
  day-ahead work and evaluates it in a rolling window. It supports the separate
  intraday warning study.
- Beltran et al. provide a human-in-the-loop forecasting framework with
  explanations, which is the closest design precedent for the operator-facing
  part of this dissertation.
