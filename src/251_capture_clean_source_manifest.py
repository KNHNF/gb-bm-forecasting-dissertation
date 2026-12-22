"""Validate one source adapter result and write its immutable manifest fragment."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent.parent; OUT=ROOT/'data'/'raw'/'prospective_clean_source_payloads'
def write_new(p,body):
 with open(p,'xb') as fh: fh.write(body)  # exclusive: refuse to overwrite any evidence file
def main(source,delivery,payload,values,available):
 d=pd.Timestamp(delivery).date().isoformat(); cutoff=pd.Timestamp(delivery).tz_localize('Europe/London').tz_convert('UTC'); available=pd.Timestamp(available)
 if available.tzinfo is None or available>=cutoff: raise ValueError('Source availability is not before London D0')
 body=payload.read_bytes(); vals=json.loads(values.read_text())
 folder=OUT/d; folder.mkdir(parents=True,exist_ok=True)
 raw=folder/f'{source}.raw'; write_new(raw,body)
 record={'delivery_date':d,'cutoff_utc':cutoff.isoformat(),'captured_at_utc':pd.Timestamp.now(tz='UTC').isoformat(),'sources':[{'source':source,'raw_file':raw.name,'raw_sha256':hashlib.sha256(body).hexdigest(),'source_available_at_utc':available.isoformat(),'values':vals}]}
 path=folder/f'{source}.manifest.json'; write_new(path,json.dumps(record,indent=2).encode()); print(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--delivery-date',required=True);p.add_argument('--payload',type=Path,required=True);p.add_argument('--values',type=Path,required=True);p.add_argument('--available-at',required=True);a=p.parse_args();main(a.source,a.delivery_date,a.payload,a.values,a.available_at)
