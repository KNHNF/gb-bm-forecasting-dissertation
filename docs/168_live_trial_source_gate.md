# Live-trial source gate

The h=48 headline daily model contains realised-cost lags for D-1 and D-7.
It is valid for the retrospective rolling evaluation because those values are
available in each historical training fold. It cannot produce a next-day live
forecast until the official published cost target reaches D-1.

On 14 October 2026, the official NESO Daily Balancing Costs resource for
2026-2027 ended on 6 October. The current historic day-ahead wind archive had
records through 14 October, but records meeting the `Forecast_Timestamp < D
00:00 UTC` rule ended on 23 April. The late rows cannot be retrospectively
treated as day-ahead forecasts.

The live trial therefore has two separate routes:

1. The lagged daily XGBoost remains the retrospective headline model. Its
   prospective deployment route is blocked until the target publication delay
   is compatible with its D-1 and D-7 inputs.
2. A context-only XGBoost candidate excludes realised-cost lags. It can be
   evaluated on the pre-declared 2024 development window and may enter a
   prospective trial only if the live wind and availability bundle validates.

This is not a model swap. The context-only result is a prospective-operability
test and must be reported separately from the protected-holdout headline result.

`src/169_build_context_only_prospective_forecast.py` is the immutable runner
for route 2. It verifies the supplied manifest and feature-bundle link, rejects
an early or incomplete capture, hashes the historical feature table and refuses
to overwrite an existing delivery-date forecast.
