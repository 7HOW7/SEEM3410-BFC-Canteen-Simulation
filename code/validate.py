"""Step 3 - Validation of the calibrated baseline (current practice: pool N=10, FCFS).

Compares simulated output with field observations, accounting for the sampling
noise of the observed statistics:
  * counter wait by 10-min block: in each replication we draw the same number of
    customers per block as Role B tracked, and take their mean (sample-mean band);
  * kiosk queue snapshots (Role A) - used in calibrating the kiosk time, so a
    consistency check only;
  * kiosk starts per block (Role A) - not used in calibration;
  * trays handed back 12:45-13:25 (Role C) - not used in calibration.
Writes out/tables/validation_*.csv|json (figure: figures.py).
Usage: python code/validate.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd
from sim import Params, Policy, gen_customers, simulate, metrics, INPUTS

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "out" / "tables", ROOT / "out" / "figs"
R = 1000
par, pol = Params(), Policy([(0, 10)], name="Baseline N=10 FCFS")
tgt = pd.read_csv(ROOT / "data" / "derived" / "target_wait_by_block.csv")
nb = tgt["count"].astype(int).values
rng = np.random.default_rng(7)

samp, full, rows = [], [], []
for r in range(R):
    res = simulate(par, pol, gen_customers(par, 20261127 + r))
    m = metrics(res, pol, par); rows.append(m)
    cw = res["t2"] - res["t1"]; blk = np.floor(res["t1"] / 10)
    s_row, f_row = [], []
    for b in range(6):
        pool = cw[blk == b]
        f_row.append(pool.mean())
        s_row.append(rng.choice(pool, nb[b], replace=len(pool) < nb[b]).mean())
    samp.append(s_row); full.append(f_row)
samp, full, M = np.array(samp), np.array(full), pd.DataFrame(rows)

lab = ["12:30", "12:40", "12:50", "13:00", "13:10", "13:20"]
V = pd.DataFrame({"block": lab, "obs_n": nb, "obs_mean": tgt["mean"].values,
                  "sim_mean": full.mean(0),
                  "band_lo": np.percentile(samp, 2.5, 0), "band_hi": np.percentile(samp, 97.5, 0)})
V["inside"] = (V.obs_mean >= V.band_lo) & (V.obs_mean <= V.band_hi)
V.to_csv(TAB / "validation_counter_wait.csv", index=False)

kq_obs = np.array(INPUTS["kiosk_snapshots"][1:])
kq = M[[f"kq_{t}" for t in (10, 20, 30, 40, 50, 60)]].values
st_obs = np.array(INPUTS["kiosk_starts_per_block"])
st = np.array(M.starts_per_block.tolist())
Q = pd.DataFrame({"time": ["12:40", "12:50", "13:00", "13:10", "13:20", "13:30"], "obs_queue": kq_obs,
                  "sim_queue": kq.mean(0), "q_lo": np.percentile(kq, 2.5, 0), "q_hi": np.percentile(kq, 97.5, 0),
                  "obs_starts": st_obs, "sim_starts": st.mean(0),
                  "s_lo": np.percentile(st, 2.5, 0), "s_hi": np.percentile(st, 97.5, 0)})
Q.to_csv(TAB / "validation_kiosk.csv", index=False)
tr = M.trays_15_55
summary = dict(R=R, trays_obs=int(sum(INPUTS["trays_12_45_13_25"])), trays_sim_mean=float(tr.mean()),
               trays_sim_band=[float(np.percentile(tr, 2.5)), float(np.percentile(tr, 97.5))],
               weighted_wait_sim=float((full.mean(0) * nb).sum() / nb.sum()),
               weighted_wait_obs=float(INPUTS["counter_wait_all"]["mean"]),
               blocks_inside=int(V.inside.sum()))
(TAB / "validation_summary.json").write_text(json.dumps(summary, indent=2))
print(V.round(2).to_string(index=False)); print(Q.round(1).to_string(index=False)); print(summary)

# The validation figure is drawn by figures.py from the two CSV files above.
