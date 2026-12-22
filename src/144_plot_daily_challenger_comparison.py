"""Visualise development-only daily challenger model accuracy."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).parent.parent; RESULTS=ROOT/'results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})

def main():
    data=pd.read_csv(RESULTS/'141_daily_challenger_metrics_development.csv').sort_values('mae')
    labels={'lag1':'Lag-1 persistence','xgb':'XGBoost','extra_trees':'Extra Trees','hist_gradient':'Histogram gradient boosting'}
    colors=['#1b9e77' if x=='extra_trees' else '#5b6b7a' for x in data.model]
    fig,ax=plt.subplots(figsize=(8,4.5)); bars=ax.barh([labels[x] for x in data.model],data.mae/1e6,color=colors)
    ax.invert_yaxis(); ax.set_xlabel('Development MAE (GBP millions per day)'); ax.set_title('Daily-cost model challengers, development window only')
    for bar,value in zip(bars,data.mae): ax.text(bar.get_width()+.02,bar.get_y()+bar.get_height()/2,f'GBP {value/1e6:.2f}m',va='center')
    ax.set_xlim(0,max(data.mae/1e6)*1.2); fig.tight_layout(); fig.savefig(RESULTS/'144_daily_challenger_comparison.png'); print('saved')
if __name__=='__main__': main()
