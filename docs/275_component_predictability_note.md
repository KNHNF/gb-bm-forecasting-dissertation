# 275: Component predictability and big-miss attribution

Label: **Development, post-hoc descriptive.** Date: 25 October 2026.

This note explains where the wider Ridge's skill and error come from. It is not a forecasting arm, not a model-selection result and not evidence for the prospective test. Script 63 already rejected component forecasting for accuracy. Nothing after 27 September 2025 is read or scored, and no prospective file or the protocol `docs/261_*` is touched.

Script: `src/275_component_predictability_dev.py`. Outputs: `results/275_*` (write-once).

## Set-up

- Model: the frozen 234 wider Ridge (median imputation, standardisation, `RidgeCV` over 25 alphas from 0.01 to 10,000), with the 234 blocks, 30-day refit, 15-day label embargo and 365-row minimum.
- Sample: the 779 scored wider dates, 2 July 2023 to 27 September 2025, 28 refits.
- Reproduction check: the re-fitted total Ridge and weekday-month mean match the saved 234 predictions exactly (maximum gap 0.0 GBP for both).
- Components: the six NESO daily balancing cost components (`neso_daily_target.parquet`), which sum to the 234 target to within 1 GBP on every scored date.
- Per-component models, two versions:
  1. **Own Ridge**: the same pipeline refitted per component, with its own `RidgeCV` alpha. Used for per-component MAE and skill.
  2. **Additive Ridge**: the same pipeline per component, with alpha fixed at the total model's alpha for that refit. Ridge is linear in the target for a fixed alpha and design, so these six forecasts sum to the total Ridge forecast (maximum gap 0.00003 GBP). This gives an exact split of the total error by component.
- Skill = 1 minus Ridge MAE divided by the MAE of the weekday-month mean for that component.
- Share of total absolute error for component k = sum over days of sign(total error) times the component k error, divided by the sum of absolute total errors. The shares add to 1. A negative share means that component's errors partly offset the total error.
- Feature contributions: for each refit, coefficient times standardised deviation of the input from the training mean. Contributions plus the intercept (the training mean of the target) reproduce each prediction exactly (maximum gap below 0.00001 GBP).

## 1. Where the cost sits

Shares of the daily total. Variance share is cov(component, total) / var(total), which adds to 1 across components. Daily-change share uses the same formula on day-to-day differences between consecutive dates.

| Component | Level share, scored days | Variance share, scored days | Daily-change variance share, scored days | Level share, all dev days | Variance share, all dev days |
|---|---|---|---|---|---|
| Constraints | 86.1% | 96.0% | 93.5% | 73.7% | 76.3% |
| Positive Reserve | 7.1% | 1.6% | 3.4% | 15.7% | 16.6% |
| Other | 3.7% | 0.9% | 1.1% | 5.4% | 3.6% |
| Frequency Control | 1.5% | 0.3% | 0.4% | 2.9% | 0.9% |
| Energy Imbalance | 1.3% | 1.0% | 1.3% | 2.0% | 2.5% |
| Negative Reserve | 0.4% | 0.1% | 0.3% | 0.4% | 0.2% |

Scored days: 779 (July 2023 to September 2025). All development days: 2,714 complete settlement days, April 2018 to September 2025. Positive Reserve mattered much more before the scored window: it was 28% of calendar-year cost in 2021, 22% in 2022 and 20% in 2023, but 5% in 2024 and 7% in 2025 to 27 September; in the scored window, the target is close to a constraint-cost series.

## 2. Component predictability and share of error

| Component | Mean actual (m GBP) | Own Ridge MAE (m GBP) | Weekday-month mean MAE (m GBP) | Skill vs weekday-month mean | Share of summed component MAE | Share of total absolute error (additive) | Share of total error variance |
|---|---|---|---|---|---|---|---|
| Constraints | 4.918 | 2.402 | 4.171 | 0.42 | 61.3% | **88.5%** | 87.4% |
| Positive Reserve | 0.404 | 0.624 | 1.190 | 0.48 | 15.9% | 7.9% | 9.5% |
| Other | 0.210 | 0.358 | 0.579 | 0.38 | 9.1% | 3.9% | 3.5% |
| Energy Imbalance | 0.072 | 0.403 | 0.529 | 0.24 | 10.3% | -0.3% | -0.6% |
| Frequency Control | 0.083 | 0.101 | 0.110 | 0.08 | 2.6% | 0.0% | -0.1% |
| Negative Reserve | 0.023 | 0.028 | 0.028 | 0.01 | 0.7% | 0.1% | 0.3% |
| Total | 5.711 | 2.636 | 4.689 | 0.44 | | 100% | 100% |

Reading the table:

- Constraints carry 88.5% of the total absolute error. Positive Reserve carries 7.9% and Other 3.9%. The remaining three components together are close to zero.
- The independent component MAEs sum to 3.92m GBP, more than the total MAE of 2.64m GBP. The difference is cancellation: Energy Imbalance and Other errors are largely unrelated to, or offset, the total error. This is why Energy Imbalance has 10% of the summed component MAE but a slightly negative share of total error.
- Skill is not limited to constraints. Positive Reserve has the highest relative skill (0.48), then Constraints (0.42) and Other (0.38). Energy Imbalance has modest skill (0.24). Frequency Control and Negative Reserve have almost none: the inputs say little about them, and they are small.
- Error is concentrated where the money is. Constraints are 86% of the level and 88.5% of the error, so the total model's weakness is mainly a constraint-cost weakness.

## 3. Big-miss attribution

Top-decile cost days: actual cost at or above 12.91m GBP, the 90th percentile of the 779 scored days (post-hoc threshold), 78 days.

| Set | Days | Mean actual | Mean forecast | Mean error | MAE | Mean constraint error |
|---|---|---|---|---|---|---|
| All scored | 779 | 5.71m | 6.21m | +0.50m | 2.64m | +0.19m |
| Top-decile cost | 78 | 16.28m | 11.61m | -4.67m | 4.92m | -5.34m |
| 20 largest absolute errors | 20 | 11.46m | 11.46m | -0.00m | 10.27m | -0.45m |

Error is forecast minus actual. Mean error by component on top-decile days: Constraints -5.34m, Positive Reserve +0.31m, Other +0.15m, Energy Imbalance +0.14m, Frequency Control +0.08m, Negative Reserve -0.01m.

Mean absolute contribution by input block (m GBP):

| Block | All scored | Top-decile | 20 largest errors |
|---|---|---|---|
| Wind (WINDFOR, DGWS wind) | 3.24 | 5.46 | 3.94 |
| DC requirement | 0.80 | 0.64 | 1.53 |
| Calendar | 1.13 | 0.98 | 1.42 |
| Demand (NDF) | 0.78 | 0.87 | 1.32 |
| IC trades | 0.59 | 0.59 | 0.78 |
| Solar | 0.40 | 0.42 | 0.41 |
| Gas SAP | 0.26 | 0.19 | 0.14 |
| School holiday | 0.12 | 0.12 | 0.09 |

On top-decile days the wind block adds a mean of +5.45m GBP and adds more than 1m GBP on 94% of them, so the model sees the right signal. It still under-forecasts on 92% of those days (median error -4.65m GBP), and the shortfall is almost all constraint cost.

The 20 largest absolute errors:

| Date | Actual (m) | Forecast (m) | Error (m) | Largest error component | Three largest block contributions |
|---|---|---|---|---|---|
| 2025-01-08 | 20.6 | 3.7 | -16.8 | Positive Reserve | demand -0.99m, calendar -0.97m, IC trades -0.76m |
| 2023-07-17 | 1.6 | 15.8 | +14.2 | Constraints | DC requirement +4.30m, calendar +2.99m, IC trades +1.87m |
| 2023-12-07 | 7.2 | 20.3 | +13.1 | Constraints | wind +10.20m, IC trades +4.39m, demand +3.57m |
| 2023-07-11 | 1.8 | 12.5 | +10.7 | Constraints | calendar +2.98m, DC requirement +2.46m, demand -1.19m |
| 2024-09-14 | 17.1 | 6.6 | -10.6 | Constraints | calendar +0.95m, DC requirement -0.92m, IC trades -0.70m |
| 2025-07-04 | 21.4 | 11.0 | -10.4 | Constraints | wind +3.87m, solar +0.61m, demand +0.51m |
| 2025-02-23 | 22.3 | 12.3 | -10.0 | Constraints | wind +7.77m, IC trades -0.55m, calendar -0.45m |
| 2024-09-10 | 21.8 | 11.9 | -9.9 | Constraints | wind +5.65m, calendar +1.06m, DC requirement -0.95m |
| 2023-07-27 | 2.1 | 11.9 | +9.8 | Constraints | DC requirement +4.25m, calendar +1.37m, demand -0.92m |
| 2025-02-03 | 18.2 | 8.6 | -9.6 | Constraints | wind +4.77m, calendar -0.99m, demand -0.80m |
| 2023-12-08 | 1.6 | 11.1 | +9.6 | Constraints | wind +6.58m, demand +2.56m, calendar -1.84m |
| 2023-07-31 | 5.6 | 15.1 | +9.5 | Constraints | calendar +2.99m, DC requirement +2.67m, IC trades +2.00m |
| 2024-12-29 | 18.5 | 9.3 | -9.3 | Constraints | wind +4.41m, IC trades -0.61m, DC requirement -0.46m |
| 2023-07-12 | 1.1 | 10.3 | +9.2 | Constraints | demand -2.57m, DC requirement +2.19m, calendar +2.19m |
| 2023-12-20 | 6.5 | 15.5 | +9.1 | Constraints | wind +10.48m, demand +2.50m, calendar -1.86m |
| 2023-09-19 | 7.1 | 16.0 | +8.9 | Constraints | wind +7.83m, calendar +2.45m, IC trades -0.87m |
| 2025-06-04 | 17.8 | 9.0 | -8.9 | Constraints | wind +3.26m, IC trades -0.47m, demand +0.45m |
| 2024-11-15 | 14.0 | 5.2 | -8.8 | Constraints | wind +0.51m, demand -0.49m, DC requirement -0.46m |
| 2023-07-15 | 8.9 | 17.4 | +8.6 | Constraints | wind +6.57m, DC requirement +6.39m, demand -4.92m |
| 2024-10-31 | 14.0 | 5.5 | -8.5 | Constraints | wind +1.01m, DC requirement -0.73m, IC trades -0.66m |

Contributions are relative to the training mean of the target, about 6.1m to 7.1m GBP depending on the refit. Per-feature contributions for every scored day are in `results/275_ridge_contributions.parquet`. Per-feature figures for the DC inputs are misleading on their own: `dc_dch_efa_sum` and `dc_dch_efa_max` are collinear, and in the July 2023 refit their coefficients are +9.1m and -8.6m GBP per standard deviation, so they offset each other. Use the block sums.

The large misses fall into four groups:

1. **Early over-forecasts from the DC requirement block (July 2023).** The DC block adds +2.2m to +6.4m GBP and calendar adds up to +3.0m GBP on days whose actual cost was 1.1m to 8.9m GBP. These are the first refits of the wider sample. Training starts in April 2022, so it includes the 2022 high-cost period (training mean 7.07m GBP). The offsetting DC coefficients shrink from about plus or minus 8.6m GBP per standard deviation in the July 2023 refit to below 1.6m GBP from the January 2024 refit. 2023 has MAE 3.77m GBP and bias +2.80m GBP, against MAE 2.27m and 2.32m GBP with bias near zero in 2024 and 2025.
2. **High-wind days without the constraint cost (September and December 2023).** The wind block adds +6.6m to +10.5m GBP but the constraint cost does not follow. High forecast wind is necessary for a large constraint bill but not sufficient. Network outages, wind location and interconnector flows also matter, and the model has no input for them.
3. **High-cost days where wind points the right way but too weakly (2024 to 2025).** On 23 February 2025, 10 September 2024, 3 February 2025, 29 December 2024 and 4 July 2025 the wind block adds +3.9m to +7.8m GBP, but the actual cost is 18m to 22m GBP. A linear wind term cannot produce the upper tail. This is the main source of the -4.67m GBP top-decile bias.
4. **High-cost days with no signal in any input.** On 8 January 2025 (actual 20.6m, forecast 3.7m GBP), 14 September 2024, 15 November 2024 and 31 October 2024, no block moves the forecast by more than about 1m GBP. On 8 January 2025 the largest error component is Positive Reserve, not Constraints. That points to a system-margin event, not a constraint event. Check this against NESO's market notices before citing it. These days are outside what the wider feature set can explain.

## 4. Relative economic value for the top-decile event

The event is "D is a top-decile cost day" (at least 12.91m GBP, base rate 0.10). Score: the Ridge forecast or the weekday-month mean. Value follows Richardson (2000): V = (E_climate - E_forecast) / (E_climate - E_perfect), with cost/loss ratio C/L from 0.01 to 0.99. Table: `results/275_rev_curve.csv`. Figure: `results/275_rev_curve.png`.

Two versions:

- **Fixed rule**: act when the forecast is at least 12.91m GBP. Ridge hit rate is 34.6% and false-alarm rate 3.9%. For the weekday-month mean they are 3.8% and 3.1%.
- **Envelope**: for each C/L, the best threshold chosen on the same 779 days. This is an in-sample upper bound, not an achievable value. A threshold of `inf` in the CSV means "never act".

| C/L | Ridge, fixed rule | Ridge, envelope (threshold) | Weekday-month mean, fixed rule | Weekday-month mean, envelope |
|---|---|---|---|---|
| 0.05 | -0.42 | 0.55 (7.1m) | -1.06 | 0.10 |
| 0.10 | 0.31 | 0.65 (8.3m) | 0.01 | 0.13 |
| 0.20 | 0.26 | 0.46 (9.8m) | -0.03 | 0.00 |
| 0.30 | 0.20 | 0.28 (12.0m) | -0.08 | 0.00 |
| 0.40 | 0.12 | 0.16 (12.0m) | -0.15 | 0.00 |
| 0.50 | 0.00 | 0.05 (13.6m) | -0.24 | 0.00 |

The Ridge forecast has positive value for C/L from about 0.1 to 0.5 under the fixed rule, peaking at 0.31. Its in-sample envelope peaks at 0.65 at C/L 0.10. The weekday-month mean has essentially no value for this event. Users whose protective action is cheap relative to the loss (low C/L) should act at a lower forecast threshold than the event threshold, around 7m to 8m GBP. With a fixed rule at the event threshold, those users lose value because the Ridge misses about two thirds of top-decile days.

## Plain-English summary

- In the scored window, the daily balancing cost is mostly a constraint cost: 86% of the money and 96% of the day-to-day variation.
- The wider Ridge has real skill on every large component. It cuts weekday-month-mean error by 42% for Constraints, 48% for Positive Reserve and 38% for Other. Frequency Control and Negative Reserve are not predictable from these inputs, but they are too small to matter.
- Constraints carry 88.5% of the total forecast error, Positive Reserve 7.9% and Other 3.9%. Improving the forecast means improving the constraint-cost forecast.
- Forecast wind is the main driver of both skill and large misses. It explains why the model sees most expensive days coming. It also explains the main failures: too little response on the most expensive days (systematic under-forecast of about 4.7m GBP on top-decile days), and false alarms on windy days when the constraint bill did not follow.
- The worst over-forecasts in July 2023 come from unstable, offsetting DC-requirement coefficients in the first refits, when training was short and included the 2022 high-cost period. This fades after early 2024.
- A few very expensive days, including 8 January 2025, have no signal in any input and are outside what this feature set can explain.
- As a warning of top-decile days, the Ridge forecast has useful economic value for users with a cost/loss ratio between about 0.1 and 0.5, where the weekday-month mean has none.

## Limits

- Post-hoc and descriptive. The top-decile threshold, the envelope thresholds and the grouping of misses were all set after seeing the development outcomes. None of this informs the frozen prospective test.
- Additive error shares use a component Ridge with the total model's alpha. Own-alpha component models give slightly different MAEs (both are reported).
- Contributions are exact for this linear model but describe the model, not causation. Collinear inputs (the DC pair, wind mean and peak) should be read as blocks.
- The component split is NESO's published accounting categories, and the categories can be revised.

## Reference

Richardson, D.S. (2000) Skill and economic value of the ECMWF ensemble prediction system. *Quarterly Journal of the Royal Meteorological Society*, 126(563), pp. 649-667.
