"""Step 2b - Alternative calibration that trusts Role C's tray count instead of Role A's demand.

Base model: demand from Role A (kiosk starts + queue changes), b fitted to Role B's waits.
It over-predicts Role C's 126 trays handed back in 12:45-13:25 (simulated ~147).
Here we scale demand down and re-fit b jointly so that the current system (N=10, FCFS)
reproduces BOTH Role B's mean counter wait and Role C's 126 trays.  The resulting
(arrival_scale, b) pair is used as one sensitivity scenario ("C-consistent demand").
Usage: python code/calibrate_alt.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd
from sim import Params, Policy, run, INPUTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "tables"
R = 300
tgt = pd.read_csv(ROOT / "data" / "derived" / "target_wait_by_block.csv")
w_n = tgt["count"].values
cw_tgt = INPUTS["counter_wait_all"]["mean"]
trays_obs = sum(INPUTS["trays_12_45_13_25"])

rows = []
for sc in np.round(np.arange(0.80, 1.001, 0.025), 3):
    for b in np.round(np.arange(1.30, 2.401, 0.05), 2):
        df = pd.DataFrame(run(Params(arrival_scale=float(sc), back_work=float(b)), Policy([(0, 10)]), R))
        blk = df[[f"cw_b{i}" for i in range(6)]].mean().values
        rows.append(dict(arrival_scale=sc, b=b, weighted_cw=float((blk * w_n).sum() / w_n.sum()),
                         trays=float(df.trays_15_55.mean())))
G = pd.DataFrame(rows); G.to_csv(OUT / "calib_alt_grid.csv", index=False)

# for each demand scale: b that matches B's wait, and the trays it then produces
line = []
for sc, g in G.groupby("arrival_scale"):
    g = g.sort_values("b")
    if not (g.weighted_cw.min() <= cw_tgt <= g.weighted_cw.max()):
        continue
    bs = float(np.interp(cw_tgt, g.weighted_cw, g.b))
    tr = float(np.interp(bs, g.b, g.trays))
    line.append(dict(arrival_scale=sc, b_star=bs, trays_at_b_star=tr))
L = pd.DataFrame(line).sort_values("arrival_scale")
print(L.round(3).to_string(index=False))
# demand scale at which the wait-matched model also gives Role C's tray count
sc_C = float(np.interp(trays_obs, L.trays_at_b_star, L.arrival_scale))
b_C = float(np.interp(sc_C, L.arrival_scale, L.b_star))
res = dict(arrival_scale=round(sc_C, 3), back_work=round(b_C, 2), trays_obs=trays_obs,
           wait_target=cw_tgt, R=R)
(ROOT / "data" / "derived" / "calibrated_alt_C.json").write_text(json.dumps(res, indent=2))
print(res)
