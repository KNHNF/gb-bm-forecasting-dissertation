# NESO day-ahead constraint-flow sensitivity

## Purpose and scope

This is a separate sensitivity extension to the dissertation's fixed DISEBSP proxy results. It does not replace the headline comparison of LEAR, XGBoost and LSTM. Its purpose is to test whether a meaningful improvement comes from genuinely forecast-available information, rather than from another model variant with unchanged inputs.

## Data and construction

The extension uses NESO's "Day Ahead Constraint Flows and Limits" data. The source describes the flow values as calculated day ahead and unchanged following publication. Raw records were de-duplicated exactly. Repeated local-clock observations on the October daylight-saving transitions were retained because they are distinct half-hourly periods. Six daily features were constructed: mean and maximum absolute constraint flow, mean limit, mean and maximum utilisation, and the number of reported constraint boundaries. Zero or invalid limits were treated as missing when calculating utilisation.

The source contains no records for 11 August 2025 or 7 November 2025. Consequently, this experiment uses an inner-joined 363-day matched sample, not the 365-day fixed daily NESO holdout. The results should retain that qualification until NESO confirms the source archive and the two missing dates.

## Evaluation design

The baseline and constraint-feature XGBoost models use the same daily target, rolling 730-day training window, forecast dates and fixed model configuration. The sole change is the addition of the six constraint-flow variables. Mean absolute error (MAE), root mean squared error (RMSE), and a daily Diebold-Mariano test on absolute loss are calculated on the matched dates. A spike day is defined by the existing rolling 90th-percentile daily-cost threshold. The review-queue measure asks what proportion of realised spike days occurs in the 10% of days ranked highest by each model's point forecast.

## Results for report use

Adding the constraint-flow features reduces daily MAE from GBP 2.377m to GBP 1.729m, a reduction of GBP 0.648m per day (27.3%). RMSE falls from GBP 3.146m to GBP 2.430m. The daily absolute-loss Diebold-Mariano statistic is -6.867 (p = 6.57e-12). Spike-day MAE falls from GBP 4.078m to GBP 3.304m, while the highest-ranked 10% of forecast days captures 59.3% of realised spike days, compared with 46.3% for the baseline.

This is evidence that forecast-available network constraint information can matter more than selecting among otherwise similar forecasters. It does not support a claim that model class alone explains the gain, and it should not be presented as a replacement for the fixed 365-day results.

## Suggested figure caption

**Figure X. Constraint-flow sensitivity on the matched NESO daily holdout.** Adding six day-ahead constraint-flow and limit aggregates to the fixed daily XGBoost setup reduced MAE by 27.3% on 363 common forecast dates. It also reduced error on realised spike days and placed a larger share of spike days in the highest-ranked 10% review queue. The two missing source dates mean this is a separate sensitivity sample rather than a replacement for the fixed 365-day holdout.
