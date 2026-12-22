# Availability residual correction, development validation

## Design

This separate daily extension starts with the saved h=48 availability-XGBoost
forecasts. For each development-validation day, a small XGBoost model is fitted
only to the preceding 180 daily out-of-sample availability-forecast residuals.
It predicts a correction using forecast-time-valid lagged market, demand, wind,
calendar and archived availability variables. The most recent 180 days are not
used by this script.

## Result

Across 224 development-validation days, daily MAE was GBP 2,705,241 for the
availability forecast and GBP 2,613,251 after residual correction, a reduction
of GBP 91,990 (3.4%). The daily Diebold-Mariano statistic was 1.320 with
p=0.187, so this is not statistically significant evidence of improvement.

## Decision

The correction is a plausible pre-specified candidate for one later final test,
but is not adopted. Do not tune its parameters or evaluate additional residual
variants on the latest 180 reserved days.
