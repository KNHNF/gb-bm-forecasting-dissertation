import importlib.util
from pathlib import Path

import pandas as pd

script=Path(__file__).resolve().parents[1]/'src'/'143_validate_live_context_bundle.py'
spec=importlib.util.spec_from_file_location('bundle',script); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

def test_bundle_aggregates_complete_sources():
    wind=pd.DataFrame({'delivery_date':['2026-10-16']*48,'Settlement_Period':range(1,49),'Wind_Forecast':[10]*48,'Capacity':[20]*48})
    demand=pd.DataFrame({'delivery_date':['2026-10-16'],'nationalDemand':[30]})
    availability=pd.DataFrame({'delivery_date':['2026-10-16']*2,'outputUsable':[40,60]})
    result=module.build_bundle(wind,demand,availability)
    assert result['wind_forecast_mean_mw']==10 and result['availability_total_mw']==100
