# Partial dependence, top 6 features, h=48 XGBoost

Same fixed-model setup as src/47 (SHAP) and src/103 (permutation
importance): one model fit on the final 730-day calibration
window, evaluated on the last 2 years of held-out data. All three
methods are directly comparable feature-for-feature.

Features shown (ranked by src/103's permutation importance):
- approx_cost_gbp_lag48
- demand_mw_lag48
- wind_mw_lag48
- month
- systemBuyPrice_lag48
- day_of_week

## Reading this

SHAP and permutation importance both rank HOW MUCH a feature matters.
Partial dependence shows the DIRECTION and SHAPE of that relationship:
does the predicted cost rise, fall, or have a nonlinear/threshold
relationship with each feature's value, holding the rest of the model
fixed and averaging over the data distribution. A monotonic curve
matching economic intuition (e.g. cost rising with the feature) is a
different, complementary form of validation from a high importance
score alone, a feature can be "important" (moves predictions a lot)
while doing so in a direction or shape that either confirms or
contradicts the mechanism the report claims for it.
