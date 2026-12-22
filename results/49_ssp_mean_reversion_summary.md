# SSP mean-reversion diagnostic

Motivated by a paper-trading side experiment outside this repo that
found strong, near-100%-win-rate paper profit from a simple
distance-from-rolling-mean rule on raw settlement-period System Sell
Price. That is not a tradeable finding (SSP is a settlement
calculation, not a bid/ask quote), but the question of whether the
underlying mean reversion is real and already reflected in this
repo's features is a fair one to answer directly.

## Autocorrelation of systemSellPrice (settlement-period lags)

| Lag (settlement periods) | ACF |
|---|---|
| 1 | 0.8048 |
| 2 | 0.7398 |
| 6 | 0.5627 |
| 12 | 0.4826 |
| 24 | 0.4528 |
| 48 | 0.4943 |

## Mean-reversion regression

`delta_t = alpha + beta * (price_{t-1} - rolling_mean_48_{t-1})`

- beta = -0.3519
- alpha = 0.0019
- R-squared = 0.1665
- n = 124,563
- implied half-life = 1.6 settlement periods (0.03 days)

## Interpretation

A negative beta means a settlement period priced above its own
trailing day average tends to fall next period, and vice versa,
that is mean reversion, measured directly rather than inferred from
backtest profit. A short half-life relative to 48 settlement
periods (one day) means most of the reversion happens within the
same day, consistent with lag1 autocorrelation already being high
enough that lag-1 persistence is a hard baseline to beat at the
settlement-period horizon: this is the same effect the paper-trade
experiment found, not a separate discovery, and it is already
represented in this repo's `systemSellPrice_lag1`,
`systemSellPrice_lag2` and `systemSellPrice_lag48` features. No new
feature is proposed here, this quantifies an effect the existing
features already capture, and offers a mechanistic explanation for
the lag-1-beats-LEAR result already on record.