"""Step 5 - Sensitivity analysis.
(a) One-at-a-time scenarios: baseline 10/10 vs recommended 10/11 (paired, CRN),
    staff-hours needed for P(T>10 min) <= 10%, and express-lane (FLEX q=2) effect.
(b) Threshold sweep over the arrival level.
Usage: python code/sensitivity.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sim import Params, Policy, run, INPUTS, CAL

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "out" / "tables"
LADDER = [(9, 9), (9, 10), (10, 10), (10, 11), (11, 11), (11, 12), (12, 12), (12, 13), (13, 13)]
TARGET = 0.10
# Decision rule (conservative): a schedule meets the target only if the UPPER end of the
# two-sided 95% CI of P(T > 10 min) is <= 10%, i.e. mean + half-width <= TARGET.


def pol(a, b, routing="FCFS", q=0):
    return Policy([(0, a), (30, b)], routing, q, name=f"{a}/{b} {routing}{q if q else ''}")


def evalp(par, p, R):
    return pd.DataFrame(run(par, p, R))


def ci(x, R):
    return stats.t.ppf(0.975, R - 1) * np.std(x, ddof=1) / np.sqrt(R)


def meets(df, R):
    return df.pT10.mean() + ci(df.pT10.values, R) <= TARGET


def needed(par, R):
    for a, b in LADDER:
        if meets(evalp(par, pol(a, b), R), R):
            return f"{a}/{b}", (a + b) / 2
    return ">13/13", np.nan


base = Params()
pooled_p = sum(INPUTS["mix_counts"]["D"].values()) / (sum(INPUTS["mix_counts"]["D"].values())
                                                      + sum(INPUTS["mix_counts"]["F"].values()))
kb = CAL["back_work_band"]
RAW_IN = json.loads((ROOT / "data" / "derived" / "model_inputs.json").read_text())
K_UPPER = float(round(RAW_IN["kiosk_mean_min"], 2))   # busy-block estimate = upper bound
# joint (demand, b) calibration that reproduces Role C's tray count (calibrate_alt.py)
ALT = json.loads((ROOT / "data" / "derived" / "calibrated_alt_C.json").read_text())
SC = [
    ("Base case", base),
    ("Arrivals -10%", replace(base, arrival_scale=0.9)),
    ("Arrivals +10%", replace(base, arrival_scale=1.1)),
    (f"Back work b = {kb[0]}", replace(base, back_work=kb[0])),
    (f"Back work b = {kb[1]}", replace(base, back_work=kb[1])),
    ("Kiosk CV = 1.0 (mean 0.87)", replace(base, kiosk_cv=1.0, kiosk_mean=0.87)),
    (f"Kiosk mean = {K_UPPER} (upper bound)", replace(base, kiosk_mean=K_UPPER)),
    ("Initial counter queue = 5", replace(base, initial_counter_queue=5)),
    ("Back work prop. to handover", replace(base, back_mode="prop")),
    (f"Constant drink share ({pooled_p:.2f})", replace(base, p_drink_const=pooled_p)),
    ("Handover lognormal (fitted)", replace(base, hand_dist="lognorm")),
    ("Joint low: arrivals -5%%, b = %.2f" % kb[0], replace(base, arrival_scale=0.95, back_work=kb[0])),
    ("Joint high: arrivals +5%%, b = %.2f, kiosk %.2f" % (kb[1], K_UPPER),
     replace(base, arrival_scale=1.05, back_work=kb[1], kiosk_mean=K_UPPER)),
    ("C-consistent: arrivals x%.2f, b = %.2f" % (ALT["arrival_scale"], ALT["back_work"]),
     replace(base, arrival_scale=ALT["arrival_scale"], back_work=ALT["back_work"])),
    ("What-if: 5 kiosks", replace(base, n_kiosks=5)),
]

if __name__ == "__main__":
    R = 1000
    rows = []
    for name, par in SC:
        b0, b1 = evalp(par, pol(10, 10), R), evalp(par, pol(10, 11), R)
        fx = evalp(par, pol(10, 10, "FLEX", 2), R)
        need, sh = needed(par, R)
        d = b1.meanT.values - b0.meanT.values
        dx = fx.meanT.values - b0.meanT.values
        rows.append(dict(scenario=name,
                         base_meanT=b0.meanT.mean(), base_pT10=b0.pT10.mean(), base_pT10_hw=ci(b0.pT10, R),
                         rec_meanT=b1.meanT.mean(), rec_pT10=b1.pT10.mean(), rec_pT10_hw=ci(b1.pT10, R),
                         base_total_h=b0.total_staff_hours.mean(), rec_total_h=b1.total_staff_hours.mean(),
                         d_meanT=d.mean(), d_meanT_hw=ci(d, R),
                         flex_d_meanT=dx.mean(), flex_d_meanT_hw=ci(dx, R),
                         flex_d_meanT_F=(fx.meanT_F - b0.meanT_F).mean(),
                         flex_d_meanT_D=(fx.meanT_D - b0.meanT_D).mean(),
                         needed=need, needed_staff_hours=sh))
        print(rows[-1])
    S = pd.DataFrame(rows); S.to_csv(TAB / "sensitivity.csv", index=False)
    print(S.round(3).to_string(index=False))

    # ---- threshold sweep over arrival level (R=1000, same CI rule)
    rows = []
    for sc in np.round(np.arange(0.80, 1.201, 0.05), 2):
        par = replace(base, arrival_scale=float(sc))
        for a, b in LADDER:
            df = evalp(par, pol(a, b), R)
            rows.append(dict(arrival_scale=sc, schedule=f"{a}/{b}", staff_hours=(a + b) / 2,
                             meanT=df.meanT.mean(), pT10=df.pT10.mean(), pT10_hw=ci(df.pT10.values, R),
                             p90T=df.p90T.mean(), total_staff_hours=df.total_staff_hours.mean()))
    T = pd.DataFrame(rows); T.to_csv(TAB / "threshold_arrivals.csv", index=False)
    need = T[T.pT10 + T.pT10_hw <= TARGET].groupby("arrival_scale").staff_hours.min()
    print(need)
