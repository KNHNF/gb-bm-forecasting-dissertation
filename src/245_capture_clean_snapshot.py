"""Store one hash-linked, pre-cut-off clean-feature snapshot without overwrite."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent.parent; RAW=ROOT/'data'/'raw'/'prospective_clean_snapshots'
def write_new(p,body):
 with open(p,'xb') as fh: fh.write(body)  # exclusive: refuse to overwrite any evidence file
def sha(b): return hashlib.sha256(b).hexdigest()
def main(source):
    body=source.read_bytes(); x=json.loads(body); required={'delivery_date','captured_at_utc','cutoff_utc','source_evidence'}
    if required-x.keys(): raise ValueError('Snapshot lacks required capture metadata')
    captured=pd.Timestamp(x['captured_at_utc']); cutoff=pd.Timestamp(x['cutoff_utc'])
    if captured.tzinfo is None or cutoff.tzinfo is None or captured>=cutoff: raise ValueError('Snapshot must be captured before cut-off')
    if not isinstance(x['source_evidence'],list) or not x['source_evidence']: raise ValueError('Snapshot lacks source evidence')
    folder=RAW/x['delivery_date']; folder.mkdir(parents=True,exist_ok=True)
    target=folder/'clean_feature_snapshot.json'; write_new(target,body)
    manifest={'delivery_date':x['delivery_date'],'captured_at_utc':x['captured_at_utc'],'cutoff_utc':x['cutoff_utc'],'snapshot_sha256':sha(body),'source_count':len(x['source_evidence'])}
    write_new(folder/'manifest.json',json.dumps(manifest,indent=2).encode('utf-8')); print(folder)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--snapshot',type=Path,required=True); main(p.parse_args().snapshot)
