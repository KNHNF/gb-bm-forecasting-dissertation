"""One final untouched-slice test of the validation-selected dynamic blend."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

ROOT=Path(__file__).parent.parent; PROC=ROOT/'data'/'processed'; RESULTS=ROOT/'results'
def main():
    s=importlib.util.spec_from_file_location('lear',ROOT/'src'/'05_lear_baseline.py'); lear=importlib.util.module_from_spec(s); s.loader.exec_module(lear)
    p=pd.read_parquet(PROC/'predictions_fou2t14d_availability_h48_full.parquet'); p['settlementDate']=pd.to_datetime(p.settlementDate)
    d=p.pivot_table(index='settlementDate',columns='model',values='prediction',aggfunc='sum'); d['actual']=p.groupby('settlementDate').approx_cost_gbp.sum()
    f=pd.read_parquet(PROC/'features.parquet',columns=['settlementDate','approx_cost_gbp_lag48']); f['settlementDate']=pd.to_datetime(f.settlementDate)
    d['lag48']=f.groupby('settlementDate').approx_cost_gbp_lag48.sum(); d=d.dropna().sort_index()
    test=d.iloc[-180:].copy(); rows=[]
    for day,row in test.iterrows():
        h=d.loc[d.index<day].tail(90); ex=np.abs(h.actual-h.availability).mean(); el=np.abs(h.actual-h.lag48).mean(); w=el/(ex+el)
        rows.append((day,row.actual,row.availability,row.lag48,w,w*row.availability+(1-w)*row.lag48))
    o=pd.DataFrame(rows,columns=['date','actual','availability','lag48','xgb_weight','dynamic_blend']); spike=o.actual>=o.actual.quantile(.9); out=[]
    for subset,label in ((o,'all_days'),(o[spike],'actual_top10pct_days')):
      for m in ('availability','lag48','dynamic_blend'):
       e=subset.actual-subset[m]; out.append({'subset':label,'method':m,'MAE':np.abs(e).mean(),'RMSE':np.sqrt(np.mean(e**2)),'n_days':len(subset)})
    dm,pv,diff=lear.diebold_mariano(o.actual-o.availability,o.actual-o.dynamic_blend,h=1)
    RESULTS.mkdir(exist_ok=True); o.to_csv(RESULTS/'61_dynamic_blend_final_predictions.csv',index=False); pd.DataFrame(out).to_csv(RESULTS/'61_dynamic_blend_final_metrics.csv',index=False); pd.DataFrame([{'dm_statistic':dm,'p_value':pv,'mean_absolute_loss_difference':diff,'n_days':len(o)}]).to_csv(RESULTS/'61_dynamic_blend_final_dm.csv',index=False); print(pd.DataFrame(out).to_string(index=False)); print(f'DM={dm:.3f}, p={pv:.4g}')
if __name__=='__main__': main()
