"""Step 6b - Why no staffing meets the target above ~+10% demand: kiosk-stage check.
For demand 110-120% of 27 Nov, compare 4 vs 5 kiosks at high staffing (R = 500, CRN).
Usage: python code/kiosk_bottleneck.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
from sim import Params, Policy, run

ROOT = Path(__file__).resolve().parents[1]
rows = []
for sc in (1.10, 1.15, 1.20):
    for nk in (4, 5):
        for a, b in [(11, 12), (12, 13), (13, 13)]:
            df = pd.DataFrame(run(replace(Params(), arrival_scale=sc, n_kiosks=nk), Policy([(0, a), (30, b)]), 500))
            rows.append(dict(arrival_scale=sc, kiosks=nk, schedule=f"{a}/{b}", meanT=df.meanT.mean(),
                             pT10=df.pT10.mean(),
                             pT10_hw=stats.t.ppf(0.975, 499) * df.pT10.std(ddof=1) / np.sqrt(500), mean_kiosk_wait=df.meanKW.mean(), mean_counter_wait=df.meanCW.mean()))
K = pd.DataFrame(rows); K.to_csv(ROOT / "out" / "tables" / "kiosk_bottleneck.csv", index=False)
print(K.round(3).to_string(index=False))
