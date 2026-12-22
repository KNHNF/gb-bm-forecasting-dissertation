"""Score a saved prospective forecast only against an explicitly saved outcome."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent.parent; RESULTS=ROOT/'results'
def _d0(day): return pd.Timestamp(day).normalize().tz_localize('Europe/London').tz_convert('UTC')
def _aware(v,what):
 t=pd.Timestamp(v)
 if t.tzinfo is None: raise ValueError(f'{what} must be timezone-aware')
 return t
def check_cutoffs(f,o):
 # forecast must be created strictly before its London D0 cut-off; outcome must post-date the delivery day
 cutoff=_aware(f['cutoff_utc'],'Forecast cut-off')
 if cutoff!=_d0(f['delivery_date']): raise ValueError('Forecast cut-off is not London D0 of its delivery date')
 if _aware(f['forecast_created_at_utc'],'Forecast creation time')>=cutoff: raise ValueError('Forecast was created at or after its cut-off')
 if 'outcome_published_at_utc' not in o: raise ValueError('Outcome has no publication timestamp')
 pub=_aware(o['outcome_published_at_utc'],'Outcome publication time')
 if pub<_d0(pd.Timestamp(f['delivery_date'])+pd.Timedelta(days=1)): raise ValueError('Outcome published before the delivery day ended')
def main(forecast,outcome,snapshot=None):
 f=json.loads(forecast.read_text()); o=json.loads(outcome.read_text())
 if f['delivery_date']!=o.get('delivery_date') or 'official_neso_daily_cost_gbp' not in o: raise ValueError('Outcome does not match forecast or is not official')
 check_cutoffs(f,o)
 if snapshot is not None and hashlib.sha256(snapshot.read_bytes()).hexdigest()!=f.get('snapshot_sha256'): raise ValueError('Snapshot hash does not match forecast')
 out=RESULTS/f"246_prospective_score_{f['delivery_date']}.json"
 if out.exists(): raise FileExistsError('Refusing to overwrite prospective score')
 actual=float(o['official_neso_daily_cost_gbp']); sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
 out.write_text(json.dumps({'delivery_date':f['delivery_date'],'actual_gbp':actual,'absolute_errors_gbp':{k:abs(actual-v) for k,v in f['models'].items()},'forecast_file':forecast.name,'outcome_file':outcome.name,'forecast_sha256':sha(forecast),'outcome_sha256':sha(outcome),'snapshot_sha256':f.get('snapshot_sha256'),'cutoff_utc':f['cutoff_utc'],'forecast_created_at_utc':f['forecast_created_at_utc'],'outcome_published_at_utc':o['outcome_published_at_utc']},indent=2)); print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--forecast',type=Path,required=True); p.add_argument('--outcome',type=Path,required=True); p.add_argument('--snapshot',type=Path); a=p.parse_args(); main(a.forecast,a.outcome,a.snapshot)
