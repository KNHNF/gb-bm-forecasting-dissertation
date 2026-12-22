"""Fetch timestamped Elexon D+2 operating-margin forecasts for development tests."""
import argparse
from pathlib import Path
import pandas as pd
import requests

ROOT=Path(__file__).parent.parent; PROC=ROOT/'data'/'processed'
URL='https://data.elexon.co.uk/bmrs/api/v1/forecast/margin/daily/history'

def fetch(start: str,end: str)->pd.DataFrame:
    rows=[]
    for date in pd.date_range(start,end,freq='D'):
        issue=(date-pd.Timedelta(days=2)).strftime('%Y-%m-%dT00:00:00Z')
        data=requests.get(URL,params={'publishTime':issue,'format':'json'},timeout=60).json()['data']
        for record in data:
            if pd.Timestamp(record['forecastDate']).normalize()==date:
                record['delivery_date']=date; rows.append(record)
    out=pd.DataFrame(rows)
    if not out.empty:
        out['publishTime']=pd.to_datetime(out['publishTime'],utc=True)
        out['margin']=pd.to_numeric(out['margin'])
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--start',required=True); p.add_argument('--end',required=True); a=p.parse_args()
    result=fetch(a.start,a.end); result.to_parquet(PROC/'elexon_margin_h48_historic.parquet',index=False); print(len(result))
