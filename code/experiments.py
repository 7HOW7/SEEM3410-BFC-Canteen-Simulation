"""Step 4 - Experiments (common random numbers: replication r uses seed 20261127+r
for every policy, so policies are compared on identical customers).

E1  staffing trade-off: pool size N1 (12:30-13:00) x N2 (13:00-13:30), FCFS.
E2  order routing (express lane for food-only orders) at fixed staffing.
Usage: python code/experiments.py
"""
import json, os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sim import Params, Policy, run

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "out" / "tables"
R = 1000
KEYS = ["meanT", "p90T", "pT10", "meanKW", "meanCW", "meanT_F", "meanT_D", "meanCW_F", "meanCW_D",
        "clear", "work_clear", "util", "staff_hours", "overrun_hours", "post_peak_hours", "total_staff_hours"]


def run_policies(par, pols, reps=R):
    out = {}
    for p in pols:
        out[p.name] = pd.DataFrame(run(par, p, reps))[KEYS]
    return out


def summarize(res, ref):
    rows = []
    z = stats.t.ppf(0.975, R - 1)
    for name, df in res.items():
        row = dict(policy=name)
        for k in KEYS:
            row[k] = df[k].mean()
            row[k + "_hw"] = z * df[k].std(ddof=1) / np.sqrt(len(df))
        for k in ("meanT", "p90T", "pT10", "total_staff_hours"):
            d = df[k].values - res[ref][k].values         # paired (CRN) difference
            row[f"d_{k}"] = d.mean(); row[f"d_{k}_hw"] = z * d.std(ddof=1) / np.sqrt(len(d))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    par = Params()
    # ---- E1 staffing grid
    pols = [Policy([(0, a), (30, b)], name=f"FCFS {a}/{b}")
            for a, b in itertools.product(range(8, 13), range(8, 14))]
    res = run_policies(par, pols)
    E1 = summarize(res, "FCFS 10/10")
    E1["N1"] = [int(p.split()[1].split("/")[0]) for p in E1.policy]
    E1["N2"] = [int(p.split()[1].split("/")[1]) for p in E1.policy]
    E1.to_csv(TAB / "E1_staffing.csv", index=False)
    print(E1[["policy", "staff_hours", "meanT", "meanT_hw", "p90T", "pT10", "meanCW", "util", "clear",
              "d_meanT", "d_meanT_hw"]].round(3).to_string(index=False))

    # ---- E2 routing at several staffing levels
    rows = []
    for (a, b) in [(10, 10), (9, 11), (10, 11), (11, 11)]:
        sch = [(0, a), (30, b)]
        pols = [Policy(sch, "FCFS", 0, name=f"{a}/{b} FCFS")]
        pols += [Policy(sch, "DED", q, name=f"{a}/{b} DED q={q}") for q in (1, 2, 3)]
        pols += [Policy(sch, "FLEX", q, name=f"{a}/{b} FLEX q={q}") for q in (1, 2, 3, 4)]
        s = summarize(run_policies(par, pols), f"{a}/{b} FCFS")
        s["staffing"] = f"{a}/{b}"
        rows.append(s)
    E2 = pd.concat(rows)
    E2.to_csv(TAB / "E2_routing.csv", index=False)
    print(E2[["policy", "meanT", "meanT_hw", "p90T", "pT10", "meanT_F", "meanT_D", "d_meanT", "d_meanT_hw",
              "d_pT10", "d_pT10_hw"]].round(3).to_string(index=False))
