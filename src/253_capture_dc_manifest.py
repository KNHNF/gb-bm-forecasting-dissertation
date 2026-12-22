"""Capture the admissible DC four-day forecast for one delivery date."""
import argparse, importlib.util, json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent.parent
def load():
 s=importlib.util.spec_from_file_location('dc',ROOT/'src'/'197_fetch_dc_4day_forecast.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main(day):
 m=load(); d=pd.Timestamp(day).normalize(); cutoff=m.delivery_cutoff_utc([d]).iloc[0]
 if pd.Timestamp.now(tz='UTC')>=cutoff: raise ValueError('Capture must occur before London D0')
 raw=m.fetch_resource(m.RESOURCE); row=m.asof_features(m.clean(raw),[d])
 if len(row)!=1 or row[['dc_dch_efa_sum','dc_dcl_efa_sum','dc_dch_efa_max','dc_dcl_efa_max']].isna().any(axis=None): raise ValueError('No complete admissible DC forecast')
 values=row.iloc[0][['dc_dch_efa_sum','dc_dcl_efa_sum','dc_dch_efa_max','dc_dcl_efa_max']].astype(float).to_dict(); payload=ROOT/'data'/'raw'/'tmp_dc_payload.json'; payload.parent.mkdir(parents=True,exist_ok=True); payload.write_text(raw.to_json(orient='records')); val=ROOT/'data'/'raw'/'tmp_dc_values.json';val.write_text(json.dumps(values));
 import subprocess,sys; subprocess.run([sys.executable,str(ROOT/'src'/'251_capture_clean_source_manifest.py'),'--source','dc_4day','--delivery-date',str(d.date()),'--payload',str(payload),'--values',str(val),'--available-at',str(row.iloc[0]['source_available_at_utc'])],check=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--delivery-date',required=True);main(p.parse_args().delivery_date)
