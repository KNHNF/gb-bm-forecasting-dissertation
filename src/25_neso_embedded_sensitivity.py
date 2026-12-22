"""Separate 332-day embedded wind and solar feature sensitivity."""
import importlib.util
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

ROOT=Path(__file__).parent.parent; PROC=ROOT/"data"/"processed"; RESULTS=ROOT/"results"
def load():
 s=importlib.util.spec_from_file_location("m",ROOT/"src"/"19_neso_daily_models.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def main():
 m=load(); base=pd.read_parquet(PROC/"neso_daily_features.parquet"); emb=pd.read_parquet(PROC/"neso_embedded_wind_solar_ex_ante.parquet"); df=base.merge(emb[["date","embedded_wind_forecast_mean_mw","embedded_solar_forecast_mean_mw"]],on="date",how="inner").dropna(); test=df.iloc[-332:]; rows=[]
 for _,r in test.iterrows():
  train=df[df.date<r.date].tail(m.CALIBRATION_ROWS); y=train.neso_daily_cost_gbp.to_numpy(float)
  for name,cols in (("baseline",m.FEATURE_COLUMNS),("embedded",m.FEATURE_COLUMNS+["embedded_wind_forecast_mean_mw","embedded_solar_forecast_mean_mw"])):
   model=XGBRegressor(**m.XGB_PARAMS); model.fit(train[cols].to_numpy(float),y); rows.append({"date":r.date,"actual":r.neso_daily_cost_gbp,"model":name,"prediction":model.predict(r[cols].to_numpy(float).reshape(1,-1))[0]})
 out=pd.DataFrame(rows); out.to_parquet(PROC/"neso_embedded_sensitivity_predictions.parquet",index=False); metrics=out.assign(abs_error=lambda x:(x.actual-x.prediction).abs()).groupby("model").agg(MAE=("abs_error","mean"),n_days=("date","count")).reset_index(); metrics.to_csv(RESULTS/"25_neso_embedded_sensitivity_metrics.csv",index=False); print(metrics.to_string(index=False))
if __name__=="__main__": main()