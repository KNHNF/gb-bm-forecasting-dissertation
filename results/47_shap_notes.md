# SHAP feature importance, h=48 XGBoost

Fixed-model approximation, see module docstring: one model fit on the final
730-day calibration window, explained with SHAP TreeExplainer
across the last 2 years of the feature table. Does not change or retrain
script 06's own rolling-window evaluation.

## Top 10 features by mean |SHAP value|

                 feature  mean_abs_shap
         demand_mw_lag48   25073.533203
   approx_cost_gbp_lag48   25014.691406
                   month   14347.537109
                    hour   13757.580078
           wind_mw_lag48   12233.653320
    systemBuyPrice_lag48    9908.602539
netImbalanceVolume_lag48    9718.490234
             day_of_week    9503.138672
   systemSellPrice_lag48    2408.999756
                  season    2148.074951

## Availability-derived features (Council of Five gap check)

No availability-derived feature is in the admissible feature set for this run.

## Reading this

Mean |SHAP value| ranks features by average impact on the model's output,
not by whether that impact is desirable. A feature ranking high does not
mean the model is right to rely on it this heavily, that judgement is the
report's, not this script's.
