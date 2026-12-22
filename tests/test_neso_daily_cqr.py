import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).parent.parent
s=importlib.util.spec_from_file_location("cqr",ROOT/"src"/"24_neso_daily_cqr.py"); cqr=importlib.util.module_from_spec(s); s.loader.exec_module(cqr)
def test_cqr_score_and_radius():
    f=pd.DataFrame({"actual_neso_daily_cost_gbp":[5.,10.],"q05":[6.,7.],"q95":[8.,9.]})
    assert cqr.score(f).tolist()==[1.,1.]
    assert cqr.radius(np.array([1.,2.,3.,4.]),.8)==4.