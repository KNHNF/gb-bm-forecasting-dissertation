# Historical GB BM cost risk note

## What the measures show

The dashboard uses daily aggregate `approx_cost_gbp`, summed from the existing settlement-period feature table. A positive daily change is treated as a cost increase. Historical VaR is the observed change at the stated percentile. Expected Shortfall is the average increase on days at or above that VaR threshold.

- 95%: VaR GBP 6,216,933; Expected Shortfall GBP 10,403,843; 129 historical tail days.
- 99%: VaR GBP 12,420,860; Expected Shortfall GBP 17,930,474; 26 historical tail days.

The latest 30-day standard deviation of daily cost changes is GBP 5,938,637. The largest observed 30-day value was GBP 11,999,065 on 2021-10-06.

## Stress scenario and exposure judgement

The existing script 11 output identifies a top-decile spike regime but does not retain event dates. The dashboard therefore uses the largest observed one-day daily-cost increase in the feature history, on 2021-09-09, as a reproducible proxy for the worst historical spike period.

Exposure is an explicit assumption: it equals the latest complete observed daily aggregate BM cost on 2026-06-28, GBP 14,939,811. Adding the historical GBP 41,254,993 shock gives a stressed daily cost of GBP 56,194,805. This is not a measured commercial position and should be replaced with an authorised position or procurement-volume assumption before operational use.

## Judgement calls and limitations

- VaR commodity definition: aggregate BM cost is used because it is the dissertation target and is already available at settlement-period level. System Buy Price and System Sell Price remain separate price series in the correlation view, rather than being silently substituted for the cost target.
- Confidence levels: both 95% and 99% are shown. The 99% result uses fewer tail observations and may be less stable, but it describes more severe historical cost increases.
- Correlations use daily percentage changes, not price levels. They describe co-movement in this historical sample and do not establish cause or predict future relationships.
- The result is a historical descriptive risk view. It does not estimate a future distribution, include hedges, account for a contractual position, or provide a trading instruction.
