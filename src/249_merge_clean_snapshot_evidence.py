"""Merge source capture manifests into the input contract for the clean live runner."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent.parent; RAW=ROOT/'data'/'raw'/'prospective_clean_source_payloads'; OUT=ROOT/'data'/'raw'/'prospective_clean_snapshots'
REQUIRED={'school_holiday_share','wind_da_earliest_mw','da_solar_mean_mw','da_solar_peak_mw','da_wind_dgws_mean_mw','da_wind_dgws_peak_mw','ndf_mean_mw','ndf_peak_mw','ndf_min_mw','dc_dch_efa_sum','dc_dcl_efa_sum','dc_dch_efa_max','dc_dcl_efa_max','ic_trades_dm1_count','ic_trades_dm1_buy_mw','ic_trades_dm1_sell_mw','sap_latest_p_kwh'}
def main(date, manifests):
 d=pd.Timestamp(date).normalize(); values={}; evidence=[]; cutoff=None; captured=[]
 for path in manifests:
  x=json.loads(Path(path).read_text());
  if x['delivery_date']!=str(d.date()): raise ValueError('Manifest delivery date mismatch')
  if cutoff is not None and x['cutoff_utc']!=cutoff: raise ValueError('Manifest cut-off mismatch')
  cutoff=cutoff or x['cutoff_utc']; captured.append(x['captured_at_utc'])
  if pd.Timestamp(x['captured_at_utc'])>=pd.Timestamp(cutoff): raise ValueError('Manifest was captured after cut-off')
  for src in x['sources']:
   raw=Path(path).parent/src['raw_file']
   if not raw.is_file(): raise FileNotFoundError(f'Raw payload missing for {path}: {raw}')
   if hashlib.sha256(raw.read_bytes()).hexdigest()!=src['raw_sha256']: raise ValueError(f'Raw payload SHA-256 mismatch for {raw} (manifest {path})')
   if pd.Timestamp(src['source_available_at_utc'])>=pd.Timestamp(cutoff): raise ValueError('Source became available after cut-off')
   overlap=set(src.get('values',{}))&set(values)
   if overlap: raise ValueError(f'Duplicate feature evidence: {sorted(overlap)}')
   values.update(src.get('values',{})); evidence.append(src)
 if REQUIRED-set(values): raise ValueError(f'Missing required features: {sorted(REQUIRED-set(values))}')
 values.update({'delivery_date':str(d.date()),'cutoff_utc':cutoff,'captured_at_utc':max(captured),'source_evidence':evidence,'day_of_week':int(d.dayofweek),'dow_sin':float(np.sin(2*np.pi*d.dayofweek/7)),'dow_cos':float(np.cos(2*np.pi*d.dayofweek/7)),'month_sin':float(np.sin(2*np.pi*d.month/12)),'month_cos':float(np.cos(2*np.pi*d.month/12))})
 folder=OUT/str(d.date()); folder.mkdir(parents=True,exist_ok=True)
 with open(folder/'snapshot.json','xb') as fh: fh.write(json.dumps(values,indent=2,default=str).encode()); print(folder/'snapshot.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--delivery-date',required=True);p.add_argument('--manifest',action='append',required=True);a=p.parse_args();main(a.delivery_date,a.manifest)
