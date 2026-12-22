# Daily h=48 model regime coverage

This artefact reports where the unchanged daily-cost XGBoost model can be
evaluated. It is not a new model-selection exercise.

## Fixed specification

The model is the script-19 daily XGBoost model: the same nine features,
730 daily-row rolling calibration, and one-day-ahead h=48 information rule.
The final 365-day holdout remains read-only. Development predictions are
generated only before the first holdout date.

## Coverage boundary

The full daily feature stack starts on 3 April 2021. Because the fixed model
also needs 730 earlier feature-complete days, it cannot fairly be evaluated
for 2019, 2020, 2021 or 2022. A shorter calibration period would be a
different model specification, not evidence for this one.

## Results

| Window | Status | Days | Lag-1 MAE | XGBoost MAE | MAE reduction |
|---|---:|---:|---:|---:|---:|
| Later 2023 | development | 99 | GBP 2.994m | GBP 2.929m | 2.2% |
| Later 2024 | development | 331 | GBP 3.059m | GBP 2.284m | 25.3% |
| 2025-01-29 to 2026-04-23 | protected holdout | 365 | GBP 3.599m | GBP 2.383m | 33.8% |

The small 2023 improvement should not be overstated. The later 2024 and
protected holdout results show a materially lower error than persistence, but
they do not establish performance during the unavailable earlier regimes.

`results/164_daily_model_regime_coverage.png` is the report figure and
`results/164_daily_model_regime_metrics.csv` is its source table.
