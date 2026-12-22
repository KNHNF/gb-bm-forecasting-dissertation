"""Capture DGWS and NDF before D0 and emit evidence for a clean snapshot."""
import argparse, hashlib, importlib.util, json
from datetime import UTC, datetime
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent.parent; RAW=ROOT/'data'/'raw'/'prospective_clean_source_payloads'
def write_new(p,body):
 with open(p,'xb') as fh: fh.write(body)  # exclusive: refuse to overwrite any evidence file
def mod(path,name):
 s=importlib.util.spec_from_file_location(name,ROOT/'src'/path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
DGWS=mod('217_fetch_elexon_solar_wind_forecast.py','dgws'); NDF=mod('218_fetch_elexon_demand_forecast.py','ndf')
def main(date):
 d=pd.Timestamp(date).normalize(); cutoff=DGWS.delivery_cutoff_utc([d]).iloc[0]; now=pd.Timestamp.now(tz='UTC')
 if now>=cutoff: raise ValueError('Capture must occur before London D0 cut-off')
 folder=RAW/str(d.date()); fetched=[]
 for name,module in [('dgws',DGWS),('ndf',NDF)]:
  raw=module.fetch_one(d)
  if name=='ndf' and raw.drop(columns=['target_date'],errors='ignore').empty and len(raw)==0: raise ValueError(f'{name} returned no rows yet (NDF issues for D appear in the 6 hours before the cut-off; the development rule uses the last one, about 22:47 UTC on D-1)')
  feat=module.features(raw.assign(_fetch_day=str(d.date()))) if name=='dgws' else module.features(raw)
  if len(feat)!=1 or feat.iloc[0].filter(like='_mw').isna().any():
   n=feat.iloc[0].get('da_n_sp') if len(feat) else None; pub=feat.iloc[0].get('source_available_at_utc') if len(feat) else None
   raise ValueError(f'{name} has incomplete admissible values (periods={n}, latest publishTime={pub}); the forecast for D is published about 16:45 UTC on D-1, so retry after that and before the cut-off')
  fetched.append((name,raw,feat))
 folder.mkdir(parents=True,exist_ok=True); records=[]
 for name,raw,feat in fetched:
  raw_path=folder/f'{name}.json'; body=raw.to_json(orient='records',date_format='iso').encode(); write_new(raw_path,body)
  records.append({'source':name,'raw_file':raw_path.name,'raw_sha256':hashlib.sha256(body).hexdigest(),'source_available_at_utc':str(feat.iloc[0]['source_available_at_utc']),'values':feat.iloc[0].filter(like='_mw').astype(float).to_dict()})
 man=folder/'dgws_ndf.manifest.json'; write_new(man,json.dumps({'delivery_date':str(d.date()),'cutoff_utc':cutoff.isoformat(),'captured_at_utc':datetime.now(UTC).isoformat(),'sources':records},default=str,indent=2).encode()); print(man)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--delivery-date',required=True);main(p.parse_args().delivery_date)
