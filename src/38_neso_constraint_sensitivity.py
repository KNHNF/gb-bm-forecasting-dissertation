"""Separate rolling sensitivity for day-ahead constraint-flow features."""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CHUNKS = PROC / "neso_constraint_sensitivity_chunks"
EXTRA = ["constraint_flow_mean_abs_mw", "constraint_flow_max_abs_mw", "constraint_limit_mean_mw", "constraint_utilisation_mean", "constraint_utilisation_max", "constraint_boundary_count"]


def module():
    spec = importlib.util.spec_from_file_location("daily", ROOT / "src" / "19_neso_daily_models.py")
    out = importlib.util.module_from_spec(spec); spec.loader.exec_module(out); return out


def frame() -> pd.DataFrame:
    base = pd.read_parquet(PROC / "neso_daily_features.parquet")
    con = pd.read_parquet(PROC / "neso_day_ahead_constraint_features.parquet")
    return base.merge(con, on="date", how="inner").dropna().sort_values("date").reset_index(drop=True)


def run(chunk: int) -> pd.DataFrame:
    m = module(); data = frame(); test = data.iloc[-363:].iloc[chunk * 10:(chunk + 1) * 10]
    if test.empty: raise ValueError("invalid chunk")
    rows=[]
    for _, row in test.iterrows():
        train=data.loc[data.date < row.date].tail(m.CALIBRATION_ROWS); y=train.neso_daily_cost_gbp.to_numpy(float)
        for name, cols in (("baseline",m.FEATURE_COLUMNS),("constraint",m.FEATURE_COLUMNS+EXTRA)):
            model=XGBRegressor(**m.XGB_PARAMS); model.fit(train[cols].to_numpy(float),y)
            rows.append({"date":row.date,"actual":row.neso_daily_cost_gbp,"model":name,"prediction":model.predict(row[cols].to_numpy(float).reshape(1,-1))[0]})
    out=pd.DataFrame(rows); CHUNKS.mkdir(parents=True,exist_ok=True); out.to_parquet(CHUNKS/f"chunk_{chunk:02d}.parquet",index=False); return out


def finalise() -> pd.DataFrame:
    out=pd.concat([pd.read_parquet(p) for p in sorted(CHUNKS.glob('chunk_*.parquet'))]); metric=out.assign(abs_error=lambda x:(x.actual-x.prediction).abs()).groupby('model').agg(MAE=('abs_error','mean'),n_days=('date','count')).reset_index()
    metric.to_csv(RESULTS/'38_neso_constraint_sensitivity_metrics.csv',index=False); out.to_parquet(PROC/'neso_constraint_sensitivity_predictions.parquet',index=False); return metric


def main():
    p=argparse.ArgumentParser(); p.add_argument('--chunk',type=int); p.add_argument('--finalise',action='store_true'); a=p.parse_args()
    if a.finalise: print(finalise().to_string(index=False))
    else: print(f"saved constraint chunk {a.chunk}: {len(run(a.chunk))//2} days")
if __name__=='__main__': main()
