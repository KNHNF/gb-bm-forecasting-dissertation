# Wind-enhanced h=48 SHAP explanation

One fixed XGBoost explanatory model was fitted on 27,169 settlement periods before the development-validation period. SHAP values explain its predictions for a fixed random sample of 2,000 validation settlement periods. This is an explanation aid, not rolling-evaluation evidence and not a causal result.

## Feature ranking

                 feature  mean_abs_shap
   wind_forecast_mean_mw   25622.257812
         demand_mw_lag48   15157.619141
                    hour   12604.574219
   approx_cost_gbp_lag48   11965.535156
netImbalanceVolume_lag48    8227.523438
           wind_mw_lag48    8112.577637
             day_of_week    7617.521973
    systemBuyPrice_lag48    6953.027832
                   month    6331.642578
                  season    3604.855225
   systemSellPrice_lag48    1471.194214
               half_hour     978.076721
              is_weekend     691.525757
