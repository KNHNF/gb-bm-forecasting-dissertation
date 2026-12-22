# Ex-ante wind and demand sensitivity data contract

## Purpose

This development-only experiment tests whether two historic day-ahead forecast
signals improve the existing h=48 XGBoost baseline. It does not alter the
headline model or the final evaluation until a later review authorises that
step.

## Forecast-time rule

For delivery date D, a feature is eligible only when its recorded forecast
timestamp is earlier than 00:00 UTC at the start of D. The script rejects a
missing timestamp, a timestamp at the cutoff, or one after it.

## Inputs

| Feature | Source file | Original public source | Timestamp used | Granularity |
| --- | --- | --- | --- | --- |
| `ndf_demand_mw` | `data/processed/ndf_day_ahead_demand.csv` | Elexon BMRS NDF archive | `publishTime_used` | Settlement period |
| `wind_forecast_mean_mw` | `data/processed/neso_day_ahead_wind_ex_ante.parquet` | NESO historic day-ahead wind archive | `forecast_timestamp_used` | Daily mean, copied to that delivery date's settlement periods |

The wind input is a daily aggregate, not a settlement-period wind forecast.
It is therefore tested as a day-level context feature only. Capacity, actual
wind, actual demand, solar output and realised flows are not included here.

## Split and protection

The matched delivery dates are ordered once after the joins and missing-value
filter. The latest 180 dates are a protected final holdout. The immediately
preceding 180 dates are the development validation period. Each forecast uses
the preceding 730 calendar days for calibration. The default command runs
validation only. Final evaluation requires `--stage final` after results
review.

## Comparison and outputs

All four arms use the same base features, rolling calibration, model settings,
matched delivery dates and target:

1. Baseline.
2. Baseline plus NDF demand forecast.
3. Baseline plus NESO wind forecast.
4. Baseline plus both forecasts.

Outputs report settlement-period and daily MAE/RMSE plus paired
Diebold-Mariano tests against the baseline. Any feature is retained only if
its timing is defensible and it improves the development comparison by a
meaningful amount. Results describe forecast-error differences, not dispatch
outcomes or NESO savings.
