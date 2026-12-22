# Permutation importance, h=48 XGBoost

Same fixed-model setup as src/47 (SHAP): one model fit on the final
730-day calibration window, evaluated on the last 2 years of
held-out data. Measures the increase in MAE when each feature's values
are independently shuffled 10 times, a different method from
SHAP's attribution-based ranking: this measures reliance on a feature's
real values for accuracy, not each feature's average contribution to
individual predictions.

## Ranked by MAE increase when shuffled

                 feature  mae_increase_mean  mae_increase_std
   approx_cost_gbp_lag48       17541.513129        119.713953
         demand_mw_lag48       14797.411944        192.157477
           wind_mw_lag48       13516.001714        117.436328
                   month       12883.511618         79.971405
    systemBuyPrice_lag48       10723.038830        152.995665
             day_of_week        8993.540865        122.907601
                    hour        8214.998010        108.218373
netImbalanceVolume_lag48        6723.923731        119.893487
   systemSellPrice_lag48        1906.431690         42.445259
                  season        1555.068999         48.428141
              is_weekend         572.113286         29.303933
               half_hour          70.735014          2.754768

A feature with mae_increase_mean near zero or negative is one the model
does not meaningfully rely on for held-out accuracy, whether or not SHAP
ranks it highly for its per-prediction contribution.

## Cross-check against SHAP (src/47)

Spearman rank correlation between the two methods' feature rankings: 0.923

                 feature  perm_rank  shap_rank  rank_difference
   approx_cost_gbp_lag48          1          2                1
         demand_mw_lag48          2          1                1
           wind_mw_lag48          3          5                2
                   month          4          3                1
    systemBuyPrice_lag48          5          6                1
             day_of_week          6          8                2
                    hour          7          4                3
netImbalanceVolume_lag48          8          7                1
   systemSellPrice_lag48          9          9                0
                  season         10         10                0
              is_weekend         11         11                0
               half_hour         12         12                0

