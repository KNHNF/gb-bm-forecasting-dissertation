"""Write one immutable prospective forecast from a timestamped clean snapshot."""
import argparse, hashlib, json
from datetime import UTC, datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).parent.parent; PROC=ROOT/'data'/'processed'; RESULTS=ROOT/'results'
FEATURES=['day_of_week','dow_sin','dow_cos','month_sin','month_cos','school_holiday_share','wind_da_earliest_mw','da_solar_mean_mw','da_solar_peak_mw','da_wind_dgws_mean_mw','da_wind_dgws_peak_mw','ndf_mean_mw','ndf_peak_mw','ndf_min_mw','dc_dch_efa_sum','dc_dcl_efa_sum','dc_dch_efa_max','dc_dcl_efa_max','ic_trades_dm1_count','ic_trades_dm1_buy_mw','ic_trades_dm1_sell_mw','sap_latest_p_kwh']
TARGET='neso_daily_cost_gbp'; EMBARGO=15
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load_snapshot(path):
    x=json.loads(path.read_text(encoding='utf-8')); required={'delivery_date','captured_at_utc','cutoff_utc',*FEATURES}; missing=required-x.keys()
    if missing: raise ValueError(f'Snapshot missing fields: {sorted(missing)}')
    captured=pd.Timestamp(x['captured_at_utc']); cutoff=pd.Timestamp(x['cutoff_utc']); delivery=pd.Timestamp(x['delivery_date']).normalize()
    if captured.tzinfo is None or cutoff.tzinfo is None or captured>=cutoff: raise ValueError('Snapshot must be timestamped before its cut-off')
    if cutoff.tz_convert('Europe/London').normalize().tz_localize(None)!=delivery: raise ValueError('Snapshot cut-off is not London delivery midnight')
    return x,delivery,cutoff
def forecast(snapshot,history,delivery):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    history=history.copy(); history.date=pd.to_datetime(history.date).dt.normalize(); train=history[history.date<=delivery-pd.Timedelta(days=EMBARGO)].dropna(subset=[TARGET,*FEATURES])
    if len(train)<365: raise ValueError('Fewer than 365 eligible embargoed training labels')
    row=pd.DataFrame([{f: snapshot[f] for f in FEATURES}])
    models={'ridge':Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',RidgeCV(alphas=np.logspace(-2,4,25)))]),'hist_gradient_boosting':Pipeline([('impute',SimpleImputer(strategy='median')),('model',HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1.,random_state=42))])}
    return {name:float(model.fit(train[FEATURES],train[TARGET]).predict(row)[0]) for name,model in models.items()},len(train),str(train.date.max().date())
def main(path):
    snapshot,delivery,cutoff=load_snapshot(path); out=RESULTS/f'244_prospective_clean_forecast_{delivery.date()}.json'
    if out.exists(): raise FileExistsError('Refusing to overwrite prospective forecast')
    values,rows,last=forecast(snapshot,pd.read_parquet(PROC/'clean_daily_development_features.parquet'),delivery)
    result={'delivery_date':str(delivery.date()),'cutoff_utc':cutoff.isoformat(),'snapshot_sha256':sha(path),'forecast_created_at_utc':datetime.now(UTC).isoformat(),'models':values,'training_rows':rows,'training_label_end':last,'label_embargo_days':EMBARGO,'scope':'prospective clean candidate, not an operator instruction'}
    out.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--snapshot',type=Path,required=True); main(p.parse_args().snapshot)
