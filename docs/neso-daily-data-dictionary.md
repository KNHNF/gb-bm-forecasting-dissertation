# NESO Daily Cost Extension: Data Contract

This document describes the separate NESO daily-cost extension. It does not
change the DISEBSP proxy target used by the dissertation baseline.

## Target

`data/processed/neso_daily_target.parquet` is built from the existing
settlement-period NESO Daily Balancing Costs archive. Its target field is
`neso_daily_cost_gbp`, the daily sum of Energy Imbalance, Frequency Control,
Positive Reserve, Constraints, Negative Reserve and Other.

The source components reconcile to `neso_total` within GBP 0.000001 per
settlement period. `is_complete_settlement_day` must be true before a row can
be used for modelling. It permits 46, 48 or 50 settlement periods to retain
daylight-saving transitions. The present archive has 26 incomplete dates,
which remain visible for audit but are excluded from future training and
evaluation.

## Feature availability gate

`results/15_ex_ante_source_ledger.csv` is the source of truth for candidate
daily inputs. A candidate may enter a feature table only after its historical
records preserve both a valid time and a publication time before the forecast
cut-off.

- Day-ahead wind: permitted. Audit 16 retained 131,128 records published
  before their target date, producing 2,732 complete daily rows from
  2018-04-20 to 2026-04-23.
- Embedded wind and solar: candidate. NESO archive documentation exposes a
  forecast timestamp, but annual coverage still requires validation.
- Generation availability: permitted from 2021-04. Existing script 09 applies
  `publishTime < forecastDate`.
- Day-ahead demand: rejected pending a durable historical archive.
- Interconnector flow: rejected. Elexon's endpoint is realised outturn, not a
  day-ahead forecast.

Official references:

- https://www.neso.energy/data-portal/day-ahead-wind-forecast
- https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts
- https://bmrs.elexon.co.uk/api-documentation/endpoint/generation/outturn/interconnectors
