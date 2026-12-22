"""Separate checkpointed CQR experiment for the NESO daily extension."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT=Path(__file__).parent.parent
PROC=ROOT/"data"/"processed"
RESULTS=ROOT/"results"
FEATURES=PROC/"neso_daily_features.parquet"
HOLDOUT_DAYS=365
CHUNK_SIZE=10
ALPHAS=(0.05,0.95)


def models_module():
    spec=importlib.util.spec_from_file_location("models",ROOT/"src"/"19_neso_daily_models.py")
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def rows(frame, split):
    usable=frame.loc[frame.is_feature_complete].sort_values("date").reset_index(drop=True)
    return usable.iloc[-730:-365] if split=="calibration" else usable.iloc[-365:]


def path(split, chunk): return PROC/f"neso_cqr_{split}_chunk_{chunk:02d}.parquet"

def quantile_model(alpha):
    base=models_module().XGB_PARAMS.copy()
    base.update(objective="reg:quantileerror",quantile_alpha=alpha)
    return XGBRegressor(**base)

def fit_chunk(frame, split, chunk):
    module=models_module(); usable=frame.loc[frame.is_feature_complete].sort_values("date").reset_index(drop=True)
    selected=rows(frame,split).iloc[chunk*CHUNK_SIZE:(chunk+1)*CHUNK_SIZE]
    if selected.empty: raise ValueError("chunk outside requested split")
    out=[]
    for _,row in selected.iterrows():
        train=usable.loc[usable.date<row.date].tail(module.CALIBRATION_ROWS)
        x=train[module.FEATURE_COLUMNS].to_numpy(float); one=row[module.FEATURE_COLUMNS].to_numpy(float).reshape(1,-1); y=train.neso_daily_cost_gbp.to_numpy(float)
        low,high=(quantile_model(a) for a in ALPHAS)
        low.fit(x,y); high.fit(x,y)
        out.append({"date":row.date,"actual_neso_daily_cost_gbp":row.neso_daily_cost_gbp,"q05":low.predict(one)[0],"q95":high.predict(one)[0]})
    return pd.DataFrame(out)

def score(frame): return np.maximum.reduce([frame.q05-frame.actual_neso_daily_cost_gbp,frame.actual_neso_daily_cost_gbp-frame.q95, np.zeros(len(frame))])
def radius(scores, confidence): return float(np.sort(scores)[min(int(np.ceil((len(scores)+1)*confidence)),len(scores))-1])

def joined(frame, split):
    expected=rows(frame,split).date.reset_index(drop=True)
    files=sorted(PROC.glob(f"neso_cqr_{split}_chunk_*.parquet"))
    data=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True).sort_values("date")
    if data.date.duplicated().any() or not data.date.reset_index(drop=True).equals(expected): raise ValueError(f"incomplete {split} chunks")
    return data

def finalise(frame):
    cal,hold=joined(frame,"calibration"),joined(frame,"holdout"); out=[]
    for confidence in (.8,.9):
        r=radius(score(cal),confidence); covered=hold.actual_neso_daily_cost_gbp.between(hold.q05-r,hold.q95+r); spike=hold.actual_neso_daily_cost_gbp>=hold.actual_neso_daily_cost_gbp.quantile(.9)
        out.append({"model":"xgb_cqr_daily","confidence":confidence,"calibration_days":len(cal),"radius_gbp":r,"coverage":covered.mean(),"mean_interval_width_gbp":((hold.q95-hold.q05)+2*r).mean(),"spike_day_coverage":covered[spike].mean()})
    result=pd.DataFrame(out); result.to_csv(RESULTS/"24_neso_daily_cqr_metrics.csv",index=False); hold.to_parquet(PROC/"neso_daily_cqr_holdout.parquet",index=False); return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--split",choices=("calibration","holdout")); ap.add_argument("--chunk",type=int); ap.add_argument("--finalise",action="store_true"); args=ap.parse_args(); frame=pd.read_parquet(FEATURES)
    if args.finalise: print(finalise(frame).to_string(index=False)); return
    if args.split is None or args.chunk is None: raise ValueError("use --split and --chunk, or --finalise")
    result=fit_chunk(frame,args.split,args.chunk); result.to_parquet(path(args.split,args.chunk),index=False); print(f"saved {args.split} chunk {args.chunk}: {len(result)} days")
if __name__=="__main__": main()