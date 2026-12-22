# Trading backtest note

This is an illustrative daily cost-spread backtest, not a claim of executable
GB Balancing Mechanism trading P&L. It uses the saved h=48 rolling,
out-of-sample XGB forecasts from 2024-06-30 to
2026-06-29 (679 days). The h=48 comparison
table selected XGB because it has the lowest common-sample
daily MAE.

## Strategy

For each day, the signal compares the forecast aggregate cost with the
lag-48 benchmark, which is the prior day's realised aggregate cost. Position
size is the forecast spread divided by a trailing 28-day
benchmark-change volatility, clipped to -1 to +1.

Three earlier versions of this script paid out a fraction of the realised
spread and each produced an impossible total, up to GBP 205.6m on a GBP 1m
notional. That was not a units bug: since the forecast tracks actual cost
closely, the forecast spread and the realised spread share sign almost
every day, which is exactly what a good forecast does, so paying out any
part of the spread with no capacity limit always overstates value. The
honest primary result is therefore the information coefficient, the
correlation between the day's position and the realised spread, which is
0.480 and is bounded -1 to 1 by
construction. A separate illustrative P&L uses a small fixed
GBP 2,000 per full position per
day, purely to show the shape of an equity curve, its size carries no claim
about a real trading outcome. Net P&L deducts
5.0 basis points of that fixed amount for each
unit of position turnover.

## What the saved forecasts caught

The signal's information coefficient against the realised spread was
0.480. The illustrative equity curve
recorded total net P&L of GBP 329,457, a Sharpe ratio of
8.62, and maximum drawdown of
GBP -6,708, on a fixed GBP 2,000
per full position, not a real notional. On the 68 highest-cost
days (top decile), its net P&L was GBP -565 and its
directional hit rate was 48.5%.

The Sharpe ratio above is high because the illustrative payoff is a fixed
stake on being directionally right, not a magnitude-weighted return, a
fixed-stake sign bet has structurally lower daily variance than a normal
trading return and is not comparable to a textbook Sharpe. Do not quote it
as a trading Sharpe, the information coefficient above is the number that
actually describes signal quality.

The three largest realised-cost days and the three worst strategy days are
listed below. They are descriptive diagnostics only, and do not turn a
forecasting error result into evidence of deployable trading performance.

### Largest realised-cost days

| settlementDate | actual_cost_gbp | position | net_pnl_gbp |
| --- | --- | --- | --- |
| 2026-04-15 | 24,514,809.23 | -0.83 | -1,660.38 |
| 2025-10-09 | 22,747,399.96 | -0.90 | -1,795.16 |
| 2026-04-17 | 22,425,375.42 | -0.95 | -1,904.25 |

### Worst strategy days

| settlementDate | actual_cost_gbp | position | net_pnl_gbp |
| --- | --- | --- | --- |
| 2024-08-13 | 9,044,627.90 | -1.00 | -2,001.52 |
| 2024-08-22 | 1,478,713.00 | 1.00 | -2,001.50 |
| 2026-06-20 | 12,264,458.36 | -1.00 | -2,001.20 |

## Judgement calls to retain in any portfolio presentation

- The 5 bps transaction cost is an explicit illustrative assumption. It is
  not derived from a specific tradable GB BM instrument.
- The position rule and GBP 1m notional are demonstration choices. They need
  market, liquidity, collateral and risk-limit evidence before use.
- The h=48 comparison CSV contains aggregate metrics, not dated forecasts.
  This backtest therefore uses the matching saved XGBoost rolling prediction
  series, and does not retrain the model.
