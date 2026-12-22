"""Score fixed full-wider versus no-DC predictions on matched dates."""
import importlib.util
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).parent.parent; RESULTS=ROOT/'results'; IN=RESULTS/'240_dc_feature_ablation_predictions.parquet'; OUT=RESULTS/'241_dc_feature_ablation_comparison.csv'
def comparison():
    spec=importlib.util.spec_from_file_location('c',ROOT/'src'/'235_clean_daily_development_comparison.py'); c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
    p=pd.read_parquet(IN); p['date']=pd.to_datetime(p.date); rows=[]
    for arm in ['ridge','hist_gradient_boosting']:
        x=c.align(p,'wider_full',arm,'wider_no_dc',arm); a=x.actual_gbp-x.prediction_left; b=x.actual_gbp-x.prediction_right; stat,pv=c.dm_absolute_error(a.to_numpy(),b.to_numpy()); rows.append({'arm':arm,'n_days':len(x),'full_mae_gbp':a.abs().mean(),'no_dc_mae_gbp':b.abs().mean(),'no_dc_vs_full_pct':100*(b.abs().mean()/a.abs().mean()-1),'dm_stat':stat,'p_value':pv})
    out=pd.DataFrame(rows); out['p_holm']=c.holm(out.p_value.tolist()); return out
def main():
    if OUT.exists(): raise FileExistsError('Refusing to overwrite comparison output')
    out=comparison(); out.to_csv(OUT,index=False); print(out.round(4).to_string(index=False))
if __name__=='__main__': main()
