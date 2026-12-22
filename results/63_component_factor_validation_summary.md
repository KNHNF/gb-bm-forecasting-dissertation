# Component-factor model, development validation

## Design

The DISEBSP proxy is reconstructed exactly as accepted offer volume multiplied
by System Buy Price plus absolute accepted bid volume multiplied by System Sell
Price. Four h=48 XGBoost models forecast those components from the direct
availability-sensitivity feature set, then reconstruct the proxy. The latest
180 matched-sample days are excluded from this experiment.

## Result

Across 383 eligible development-validation days, direct availability XGBoost
had daily MAE of GBP 2,874,864. The reconstructed component-factor forecast
had daily MAE of GBP 3,000,199, worse by GBP 125,334 (4.4%). The daily DM
statistic was -1.828 with p=0.068.

## Decision

Reject the factor model. Separately forecasting price and accepted volumes
adds error that outweighs any benefit from their separate persistence. Do not
evaluate it on the latest 180 reserved days.
