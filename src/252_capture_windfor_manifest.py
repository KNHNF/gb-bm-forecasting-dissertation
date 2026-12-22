"""Capture the pre-cut-off WINDFOR earliest issue as a clean snapshot fragment.
Train/serve match: src/210 fetched from=D&to=D, which returns a single hourly point (settlementPeriod 3, startTime 00:00Z of D, published ~03:30Z two days earlier), so wind_da_earliest_mw in training is that point, not a full-day mean.
"""
import argparse, hashlib, json, urllib.parse, urllib.request
from datetime import UTC, datetime
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent.parent; OUT=ROOT/'data'/'raw'/'prospective_clean_source_payloads'; BASE='https://data.elexon.co.uk/bmrs/api/v1/forecast/generation/wind/earliest'
def write_new(p,body):
 with open(p,'xb') as fh: fh.write(body)  # exclusive: refuse to overwrite any evidence file
def cutoff(day): return pd.Timestamp(day).tz_localize('Europe/London').tz_convert('UTC')
def main(day):
 d=pd.Timestamp(day).normalize(); c=cutoff(d)
 if pd.Timestamp.now(tz='UTC')>=c: raise ValueError('Capture must be before London D0')
 q=urllib.parse.urlencode({'from':f'{d:%Y-%m-%d}','to':f'{d:%Y-%m-%d}','format':'json'})  # date-only query exactly as src/210 used for the training feature
 body=urllib.request.urlopen(f'{BASE}?{q}',timeout=60).read(); rows=pd.DataFrame(json.loads(body)['data']); rows['settlementDate']=pd.to_datetime(rows['settlementDate']).dt.normalize(); rows['publish']=pd.to_datetime(rows['publishTime'],utc=True); rows['generation']=pd.to_numeric(rows['generation'],errors='coerce'); rows=rows[(rows.settlementDate==d)&(rows.publish<c)]
 if len(rows)<1 or rows.generation.isna().any(): raise ValueError('No admissible WINDFOR earliest rows for D published before the cut-off')
 folder=OUT/str(d.date()); folder.mkdir(parents=True,exist_ok=True); raw=folder/'windfor.raw.json'; write_new(raw,body)
 rec={'delivery_date':str(d.date()),'cutoff_utc':c.isoformat(),'captured_at_utc':datetime.now(UTC).isoformat(),'sources':[{'source':'windfor_earliest','raw_file':raw.name,'raw_sha256':hashlib.sha256(body).hexdigest(),'source_available_at_utc':rows.publish.max().isoformat(),'values':{'wind_da_earliest_mw':float(rows.generation.mean())}}]}
 write_new(folder/'windfor.manifest.json',json.dumps(rec,indent=2).encode()); print(folder/'windfor.manifest.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--delivery-date',required=True);main(p.parse_args().delivery_date)
