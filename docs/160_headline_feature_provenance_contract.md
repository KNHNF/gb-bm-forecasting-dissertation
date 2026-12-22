# Headline daily feature provenance contract

## Purpose and horizon

The headline task forecasts total published GB balancing cost for all 48
settlement periods in delivery day D before D begins. A daily source is
admissible only when its recorded publication date is no later than D-1. A
timestamped source is admissible only when its issue time is before 00:00 UTC
on D. This table freezes the meaning of existing features and records why a
candidate is in or out.

The final 365 complete daily observations remain untouched while this contract
is settled. A field can enter only after a timing audit, a pre-specified
development comparison and, if it wins, independent confirmation.

## Target

| Item | Definition and source | Timing status | Treatment |
| --- | --- | --- | --- |
| `neso_daily_cost_gbp` | Official NESO published aggregate daily balancing cost, in GBP. Source and reconciliation scripts: `src/06_reconcile_target.py` and `src/109_fetch_bsuos_daily_costs.py`. | Outcome only. It is not an input feature. | Headline target. It does not recreate individual BM dispatch or NESO savings. |

## Current headline baseline features

| Feature | Definition and unit | Source | Availability rule | Transformation | Status and reason |
| --- | --- | --- | --- | --- | --- |
| `cost_lag1_gbp` | Previous complete daily published cost, GBP/day. | Prior values of the target. | Strictly before D. | None. | Included. Strong persistence benchmark. |
| `cost_lag7_gbp` | Cost for the comparable day seven days earlier, GBP/day. | Prior values of the target. | Strictly before D. | None. | Included. Captures weekly pattern without same-day information. |
| `wind_forecast_mean_mw` | Daily mean of day-ahead wind forecast, MW. | Archived forecast series prepared in the feature pipeline. | Issue time checked by the h=48 source audit. | Daily aggregation. | Included. Forecast, not realised wind generation. |
| `wind_forecast_peak_mw` | Daily maximum of day-ahead wind forecast, MW. | Same archived forecast series. | Same as mean wind forecast. | Daily aggregation. | Included. Retains high-wind shape information. |
| `wind_capacity_mean_mw` | Daily mean installed wind capacity, MW. | Capacity series in the feature pipeline. | Slow-moving public capacity information known before D. | Daily aggregation. | Included. Supports interpretation of forecast level. |
| `availability_total_mw` | Forecast available generation, MW. | Elexon FOU2T14D generation-availability data. | Passed London h=48 cut-off audit, see `docs/70_data_acquisition_register.md`. | Daily aggregation. | Included. Previously evaluated as an admissible availability sensitivity. |
| `day_of_week` | Delivery-day weekday index. | Calendar. | Known before D. | Integer category. | Included. |
| `month_sin`, `month_cos` | Cyclical delivery-month encoding. | Calendar. | Known before D. | Sine and cosine. | Included. |

## Candidates tested, pending or excluded

| Candidate | Source and timing evidence | Decision at this stage |
| --- | --- | --- |
| OPMR: peak demand, generator availability, generation-availability margin, total, national surplus, minimum demand | NESO daily OPMR. Complete, D-1-admissible selections for 2022, 2023 and 2024. | Excluded from the headline set. It won in 2024 development but failed unchanged 2022 and 2023 checks. Do not tune or re-test it as a daily h=48 candidate. |
| Daily demand, margin, surplus and availability context | Official daily sources with source-time audits and 2024 development data. The 2023 confirmation collection had only 0.8% margin, 41.4% surplus and 1.9% availability coverage. | Excluded. The 2024 near-miss, DM p=0.055, cannot receive a fair independent matched confirmation. |
| INDGEN | Elexon source passes D-1 timing but exposes only 8 to 10 settlement periods per delivery day in the audited quarter. | Excluded as an all-day daily input. |
| DGWS, aggregate day-ahead generation, LOLP and de-rated margin | Candidate audit found no eligible historic D-1 selection. | Excluded from the day-ahead contract. |
| Forecast-weather uncertainty | Historic forecast vintages not sufficient across the full feature period. Realised ERA5 is diagnostic only. See `docs/72_weather_forecast_vintage_audit.md`. | Blocked pending a documented archive with run time, delivery time and retained vintages. |
| GDELT exceptional-event signal | Archived 15-minute batches exist, but exact article-publication timing is incomplete and source-topic choices can create selection bias. | Excluded from the daily model. It may return only in a separately pre-specified settlement-period warning test with false-alert metrics. |
| FPN, MEL/MIL, PN revisions and bid-offer ladders | Operational information becomes relevant close to delivery, not at h=48. | Reserve for a separately specified intraday stress-warning study. |
| Football, broadcasts and bank holidays | Calendar registry has deterministic holidays and DST. Football provenance did not yet justify a h=48 feature test. | Keep deterministic calendar information only. Do not add realised events retrospectively. |

## Implementation controls

1. Use the feature names in `src/19_neso_daily_models.py` as the baseline
   schema. Do not silently substitute same-day outturn values.
2. Retain a source URL or resource identifier, retrieval record and source
   hash for every new downloaded input.
3. Missing source values mean the affected date is excluded from that matched
   sensitivity, not interpolated into a claimed operational forecast.
4. Once OPMR and the existing daily-context near-miss are each closed or
   independently confirmed, this table becomes the frozen Stage 2 contract.
