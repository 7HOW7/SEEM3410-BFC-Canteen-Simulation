"""Model verification (does the code do what the model description says?).

V1  conservation      every generated customer is served exactly once; counts match
V2  time ordering     arrival <= kiosk start <= t1 <= t2 <= t3, all waits >= 0
V3  FCFS discipline   with one counter line, service starts in the order customers joined
V4  staff capacity    no staff member does two jobs at once; concurrent jobs <= N(t)
V5  class timing      class share follows the counter-entry time t1 (not kiosk arrival)
V6  reproducibility   same seed -> identical results; CRN: identical customers across policies
V7  staff-time books  busy time = sum(handover + back work); utilisation <= 1
V8  analytic check    with kiosks bypassed, Poisson arrivals, exponential service and b = 0,
                      the counter wait matches the Erlang-C (M/M/c) formula
Writes out/tables/verification.csv; exits with an error if any test fails.
Usage: python code/verify.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sim import Params, Policy, gen_customers, simulate, metrics, run

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-9
results = []


def record(name, ok, detail):
    results.append(dict(test=name, passed=bool(ok), detail=detail))
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)


base = Params()
POLS = [Policy([(0, 10)]), Policy([(0, 10), (30, 11)]), Policy([(0, 12), (30, 9)]),
        Policy([(0, 10), (30, 11)], "DED", 2), Policy([(0, 10), (30, 11)], "FLEX", 2)]
SCEN = [base, replace(base, arrival_scale=1.2), replace(base, initial_counter_queue=5),
        replace(base, back_mode="prop"), replace(base, hand_dist="lognorm"), replace(base, n_kiosks=5)]

# ---- V1-V5, V7 on many replications, scenarios and policies -------------------------
n_runs = 0
bad = dict(cons=0, order=0, fcfs=0, cap=0, cls=0, books=0)
for par in SCEN:
    for pol in POLS:
        for r in range(40):
            cust = gen_customers(par, 20261127 + r)
            res = simulate(par, pol, cust, trace=True)
            n_runs += 1
            arr, tk, t1, t2, t3, kind = (res[k] for k in ("arr", "tk", "t1", "t2", "t3", "kind"))
            # V1 conservation
            jobs = res["jobs"]
            served = [j[1] for j in jobs]
            if not (np.isfinite(t3).all() and len(served) == len(arr) == len(set(served))):
                bad["cons"] += 1
            # V2 ordering / non-negative waits
            if not ((tk >= arr - EPS) & (t1 >= tk - EPS) & (t2 >= t1 - EPS) & (t3 >= t2 - EPS)).all():
                bad["order"] += 1
            # V3 FCFS: sort by t1 -> t2 non-decreasing (single line only)
            if pol.routing == "FCFS":
                o = np.lexsort((np.arange(len(t1)), t1))
                if (np.diff(t2[o]) < -EPS).any():
                    bad["fcfs"] += 1
            # V4 capacity: per staff no overlap; concurrent jobs <= N(t) (+ staff still
            # finishing after a reduction, who may not START new jobs)
            J = pd.DataFrame(jobs, columns=["sid", "i", "start", "end"])
            for _, g in J.groupby("sid"):
                g = g.sort_values("start")
                if (g.start.values[1:] < g.end.values[:-1] - EPS).any():
                    bad["cap"] += 1
            sched = sorted(pol.schedule)
            N_at = lambda t: [n for (s, n) in sched if s <= t + EPS][-1]
            for s0 in J.start.values:
                active = ((J.start <= s0 + EPS) & (J.end > s0 + EPS)).sum()
                started_after_change = ((J.start <= s0 + EPS) & (J.end > s0 + EPS) &
                                        (J.start >= 30 - EPS)).sum() if s0 >= 30 else active
                if started_after_change > N_at(s0) or active > max(n for _, n in sched):
                    bad["cap"] += 1
                    break
            # V5 class timing: handover drawn for the class decided at t1
            p = np.where(t1 < 20, par.p_drink_early, par.p_drink_late)
            exp_d = cust["cls_u"] < p
            if not (np.array_equal(exp_d, res["is_d"]) and
                    np.allclose(res["hand"], np.where(exp_d, cust["hand_d"], cust["hand_f"]))):
                bad["cls"] += 1
            # V7 books
            m = metrics(res, pol, par)
            if not (abs(res["busy_time"] - (res["hand"] + res["back"]).sum()) < 1e-6 and 0 < m["util"] <= 1 + EPS
                    and res["work_clear"] >= np.nanmax(t3) - EPS):
                bad["books"] += 1
desc = f"{n_runs} runs (6 scenarios x 5 policies x 40 seeds)"
record("V1 conservation", bad["cons"] == 0, f"{desc}; every customer served exactly once")
record("V2 time ordering, waits >= 0", bad["order"] == 0, desc)
record("V3 FCFS order (single line)", bad["fcfs"] == 0, desc)
record("V4 staff capacity", bad["cap"] == 0, f"{desc}; no overlap per staff, jobs <= N(t)")
record("V5 class assigned at counter entry", bad["cls"] == 0, desc)
record("V7 staff-time bookkeeping", bad["books"] == 0, f"{desc}; busy time balances, util <= 1")

# ---- V6 reproducibility and CRN -------------------------------------------------------
a = pd.DataFrame(run(base, Policy([(0, 10), (30, 11)]), 20)).drop(columns="starts_per_block")
b = pd.DataFrame(run(base, Policy([(0, 10), (30, 11)]), 20)).drop(columns="starts_per_block")
c1, c2 = gen_customers(base, 20261127 + 3), gen_customers(base, 20261127 + 3)
same_c = all(np.array_equal(c1[k], c2[k]) for k in c1)
r1 = simulate(base, Policy([(0, 9)]), c1); r2 = simulate(base, Policy([(0, 12)]), c2)
crn = np.array_equal(r1["arr"], r2["arr"]) and np.allclose(r1["tk"], r2["tk"])  # kiosk stage unaffected by staff
record("V6 reproducibility and CRN", a.equals(b) and same_c and crn,
       "same seed -> identical outputs; two staffing levels see identical arrivals and kiosk starts")

# ---- V8 Erlang-C analytic check -------------------------------------------------------
lam, mu, c, H = 3.0, 1.0, 4, 3000.0          # per minute; 3,000-min runs
par = replace(base, arrivals_per_block=[lam * 10] * int(H / 10), horizon=H, initial_kiosk_queue=0,
              n_init_in_service=0, kiosk_down=None, n_kiosks=1, kiosk_mean=1e-7, kiosk_cv=1.0,
              hand_F=(1.0, 1.0 / mu), hand_D=(1.0, 1.0 / mu), back_work=0.0)
waits = []
for r in range(30):
    res = simulate(par, Policy([(0, c)]), gen_customers(par, 99 + r))
    keep = res["arr"] > 300                   # discard 300-min warm-up (system starts empty)
    waits.append(np.mean((res["t2"] - res["t1"])[keep]))
waits = np.array(waits)
a_ = lam / mu
pc = (a_ ** c / math.factorial(c)) * (c / (c - a_))
P_wait = pc / (sum(a_ ** k / math.factorial(k) for k in range(c)) + pc)
Wq = P_wait / (c * mu - lam)
hw = stats.t.ppf(0.975, len(waits) - 1) * waits.std(ddof=1) / np.sqrt(len(waits))
record("V8 Erlang-C (M/M/4, rho = 0.75)", abs(waits.mean() - Wq) <= hw,
       f"simulated Wq = {waits.mean():.4f} +/- {hw:.4f} min (30 runs) vs Erlang C {Wq:.4f} min")

pd.DataFrame(results).to_csv(ROOT / "out" / "tables" / "verification.csv", index=False)
if not all(r["passed"] for r in results):
    sys.exit("verification failed")
print("all verification tests passed")
