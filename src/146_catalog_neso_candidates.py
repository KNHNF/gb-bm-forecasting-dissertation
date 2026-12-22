"""Create a broad NESO Layer-0 candidate catalogue without feature use."""
from pathlib import Path
import pandas as pd
import requests

ROOT=Path(__file__).parent.parent; RESULTS=ROOT/'results'
TERMS=['forecast','demand','wind','solar','constraint','congestion','interconnector','margin','availability','outage','generation','weather','carbon','reserve','balancing']

def main():
    rows=[]
    for term in TERMS:
        data=requests.get('https://api.neso.energy/api/3/action/package_search',params={'q':term,'rows':100},timeout=60).json()['result']['results']
        for item in data:
            rows.append({'search_term':term,'title':item.get('title'),'name':item.get('name'),'notes':item.get('notes',''),'resources':len(item.get('resources',[])),'url':'https://www.neso.energy/data-portal/'+item.get('name','')})
    out=pd.DataFrame(rows).drop_duplicates('name').sort_values('title')
    out.to_csv(RESULTS/'146_neso_layer0_catalogue.csv',index=False)
    print(f'{len(out)} unique NESO candidates')
if __name__=='__main__': main()
