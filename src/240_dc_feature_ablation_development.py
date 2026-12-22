"""Run the frozen development-only full-wider versus no-DC ablation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).parent.parent; RESULTS=ROOT/'results'; PROC=ROOT/'data'/'processed'
DOC=ROOT/'docs'/'240_dc_feature_ablation_development_protocol.md'
HASH='3e4a8fe275d9e1f4256f3de54df5fb537d2318c797177c96f5d7ac50ee4cce84'
OUT=RESULTS/'240_dc_feature_ablation_predictions.parquet'; LOG=RESULTS/'240_dc_feature_ablation_refits.csv'; MANIFEST=RESULTS/'240_dc_feature_ablation_manifest.json'

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def screen():
    spec=importlib.util.spec_from_file_location('screen234',ROOT/'src'/'234_clean_daily_development_screen.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def run():
    if digest(DOC)!=HASH: raise ValueError('Frozen protocol hash does not match')
    if any(p.exists() for p in [OUT,LOG,MANIFEST]): raise FileExistsError('Refusing to overwrite ablation outputs')
    mod=screen(); frame=mod.validate_frame(pd.read_parquet(PROC/'clean_daily_development_features.parquet'))
    no_dc=[c for c in mod.WIDER if not c.startswith('dc_')]
    mod.GROUPS={'wider_full':(mod.WIDER,'is_wider_complete'),'wider_no_dc':(no_dc,None)}
    predictions=[]; logs=[]
    for group in mod.GROUPS:
        p,l=mod.predict_group(mod.eligible_rows(frame,group),group); predictions.append(p); logs.append(l)
    pred=pd.concat(predictions,ignore_index=True); refits=pd.concat(logs,ignore_index=True)
    pred.to_parquet(OUT,index=False); refits.to_csv(LOG,index=False)
    MANIFEST.write_text(json.dumps({'protocol_sha256':HASH,'input_sha256':digest(PROC/'clean_daily_development_features.parquet'),'scope':'development only, not final evaluation'},indent=2),encoding='utf-8')
    print(pred.groupby(['group','arm']).agg(n_days=('date','size'),date_min=('date','min'),date_max=('date','max')).to_string())

if __name__=='__main__': run()
