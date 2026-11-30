"""Step 1 - Data preparation and input analysis.

Reads the three raw field workbooks (27 Nov 2026, BFC canteen, CUHK) and writes
the cleaned tables and fitted model inputs to data/derived/.

Usage:  python code/data_prep.py
"""
import json
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DER = ROOT / "data" / "derived"
DER.mkdir(parents=True, exist_ok=True)

T0 = 12 * 3600 + 30 * 60  # 12:30:00 = simulation time 0 (seconds of day)


def clock_to_min(txt):
    """'12.32.42' or '12.44.33.' -> minutes after 12:30. Anything else -> None."""
    if txt is None:
        return None
    m = re.fullmatch(r"(\d{1,2})\.(\d{2})\.(\d{2})\.?", str(txt).strip())
    if not m:
        return None
    h, mi, s = map(int, m.groups())
    return (h * 3600 + mi * 60 + s - T0) / 60.0


# ----------------------------------------------------------------- Role A
wsA = openpyxl.load_workbook(RAW / "BFC_RoleA_Arrivals.xlsx").worksheets[0]
snap = []
for r in range(14, 21):  # rows 12:30 ... 13:30
    t = wsA.cell(r, 1).value
    snap.append(dict(time=t,
                     t_min=(int(t[:2]) * 60 + int(t[3:5])) - (12 * 60 + 30),
                     counter_cum=int(wsA.cell(r, 2).value),
                     queue_inside=int(wsA.cell(r, 4).value),
                     queue_outside=int(wsA.cell(r, 5).value),
                     balked_raw=wsA.cell(r, 6).value,
                     left_at_kiosk_raw=wsA.cell(r, 8).value,
                     notes=wsA.cell(r, 7).value))
snap = pd.DataFrame(snap)
snap["queue_total"] = snap.queue_inside + snap.queue_outside
snap.to_csv(DER / "kiosk_snapshots.csv", index=False)

blk = pd.DataFrame({
    "block": range(6),
    "start": snap.time[:-1].values,
    "end": snap.time[1:].values,
    "kiosk_starts": np.diff(snap.counter_cum.values),
    "queue_start": snap.queue_total[:-1].values,
    "queue_end": snap.queue_total[1:].values,
})
# Arrivals to the kiosk queue by flow balance: starts + change in waiting line.
blk["arrivals_est"] = blk.kiosk_starts + blk.queue_end - blk.queue_start
# Kiosk-minutes available (kiosk 2 down 12:31-12:33, Role A note).
blk["kiosk_minutes"] = 40.0
blk.loc[0, "kiosk_minutes"] = 38.0
blk["queue_positive_both_ends"] = (blk.queue_start > 0) & (blk.queue_end > 0)
blk["mean_kiosk_time_if_busy"] = blk.kiosk_minutes / blk.kiosk_starts
blk.to_csv(DER / "kiosk_blocks.csv", index=False)

# Kiosks treated as continuously busy when people were waiting at both snapshot ends.
busy = blk[blk.queue_positive_both_ends]
kiosk_mean = busy.kiosk_minutes.sum() / busy.kiosk_starts.sum()

# ----------------------------------------------------------------- Role B
wsB = openpyxl.load_workbook(RAW / "BFC_RoleB_CounterTimes.xlsx").worksheets[0]
rec = []
for r in range(8, 78):
    v = [wsB.cell(r, c).value for c in range(1, 9)]
    if v[0] is None:
        continue
    rec.append(dict(id=v[0], desc=v[1], item=v[2],
                    qr_raw=v[3], t1_raw=v[4], t2_raw=v[5], t3_raw=v[6],
                    t1=clock_to_min(v[4]), t2=clock_to_min(v[5]), t3=clock_to_min(v[6])))
B = pd.DataFrame(rec)


def order_class(item):
    """Observable at the kiosk: does the order contain a drink?
    F = food only (rice / noodles), D = contains a drink (juice / coffee)."""
    if not isinstance(item, str):
        return None
    it = item.lower()
    return "D" if ("juice" in it or "coffee" in it) else "F"


B["cls"] = B.item.map(order_class)
ok12 = B.t1.notna() & B.t2.notna() & (B.t2 >= B.t1)
ok23 = B.t2.notna() & B.t3.notna() & (B.t3 >= B.t2)
B["wait"] = np.where(ok12, B.t2 - B.t1, np.nan)
B["handover"] = np.where(ok23, B.t3 - B.t2, np.nan)
B["strict"] = ok12 & ok23 & B.t3.notna()
B["block"] = np.where(B.t1.notna(), np.floor(B.t1 / 10).clip(0, 5), np.nan)
B.to_csv(DER / "counter_records.csv", index=False)

# Order-class mix by period (all records with an item and a join time)
mix = B.dropna(subset=["cls", "t1"]).copy()
mix["period"] = np.where(mix.t1 < 20, "12:30-12:50", "12:50-13:30")
mix_tab = pd.crosstab(mix.period, mix.cls)
p_drink = (mix_tab["D"] / mix_tab.sum(axis=1)).to_dict()

# Handover-time fits by class (pairwise-valid t2->t3)
fits = {}
fit_rows = []
for c in ["F", "D", "ALL"]:
    x = B.handover.dropna() if c == "ALL" else B[B.cls == c].handover.dropna()
    x = x[x > 0].values
    for name, dist in [("gamma", stats.gamma), ("lognorm", stats.lognorm),
                       ("weibull", stats.weibull_min), ("expon", stats.expon)]:
        p = dist.fit(x, floc=0)
        ks = stats.kstest(x, dist.cdf, args=p)
        k = len(p) - 1
        aic = 2 * k - 2 * np.sum(dist.logpdf(x, *p))
        # parametric-bootstrap K-S p-value (parameters re-estimated in every bootstrap
        # sample, so the test is not optimistic as the plain K-S p-value with fitted
        # parameters is); 500 resamples, seed 11
        pb = np.nan
        if name in ("gamma", "lognorm"):
            gb = np.random.default_rng(11)
            cnt = 0
            for _ in range(500):
                y = dist.rvs(*p, size=len(x), random_state=gb)
                q = dist.fit(y, floc=0)
                cnt += stats.kstest(y, dist.cdf, args=q).statistic >= ks.statistic
            pb = (cnt + 1) / 501
        fit_rows.append(dict(cls=c, dist=name, n=len(x), mean=x.mean(), sd=x.std(ddof=1),
                             params=str(tuple(round(float(q), 4) for q in p)),
                             KS=ks.statistic, KS_p=ks.pvalue, KS_p_boot=pb, AIC=aic))
    a, _, sc = stats.gamma.fit(x, floc=0)
    ls, _, lsc = stats.lognorm.fit(x, floc=0)
    fits[c] = dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                   gamma_shape=float(a), gamma_scale=float(sc),
                   lognorm_s=float(ls), lognorm_scale=float(lsc))
pd.DataFrame(fit_rows).to_csv(DER / "handover_fits.csv", index=False)

fx = B[B.cls == "F"].handover.dropna()
dx = B[B.cls == "D"].handover.dropna()
mwu = stats.mannwhitneyu(fx, dx, alternative="two-sided")
welch = stats.ttest_ind(fx, dx, equal_var=False)

# Calibration / validation targets: counter wait by block of t1 (pairwise valid)
tw = B.dropna(subset=["wait"]).groupby("block").wait.agg(["count", "mean", "std"]).reset_index()
tw.to_csv(DER / "target_wait_by_block.csv", index=False)
wall = B.wait.dropna()

# ----------------------------------------------------------------- Role C
wsC = openpyxl.load_workbook(RAW / "BFC_RoleC_Filled_v2.xlsx").worksheets[0]
servers = int(wsC.cell(7, 2).value)
kitchen = int(wsC.cell(7, 3).value)
trays = [int(wsC.cell(r, 5).value) for r in range(21, 25)]

inputs = dict(
    source_date="2026-11-27 (Fri)",
    horizon_min=60,
    block_len_min=10,
    arrivals_per_block=blk.arrivals_est.astype(int).tolist(),
    kiosk_starts_per_block=blk.kiosk_starts.astype(int).tolist(),
    initial_kiosk_queue=int(snap.queue_total.iloc[0]),
    kiosk_snapshots=snap.queue_total.astype(int).tolist(),
    n_kiosks=4,
    kiosk_down=[1.0, 3.0],          # kiosk 2 broken 12:31-12:33 (Role A note)
    kiosk_mean_min=float(kiosk_mean),
    kiosk_mean_blocks_used=busy.block.tolist(),
    kiosk_cv=1.0,                   # ASSUMED (not observed); tested in sensitivity
    p_drink_by_period={"0-20": float(p_drink["12:30-12:50"]),
                       "20-60": float(p_drink["12:50-13:30"])},
    mix_counts=mix_tab.to_dict(),
    handover=fits,
    class_test=dict(F_n=int(len(fx)), F_mean=float(fx.mean()), D_n=int(len(dx)),
                    D_mean=float(dx.mean()), MWU_p=float(mwu.pvalue), Welch_p=float(welch.pvalue)),
    counter_wait_all=dict(n=int(len(wall)), mean=float(wall.mean()), sd=float(wall.std(ddof=1)),
                          ci95=[float(wall.mean() - 1.96 * wall.std(ddof=1) / np.sqrt(len(wall))),
                                float(wall.mean() + 1.96 * wall.std(ddof=1) / np.sqrt(len(wall)))]),
    staff_observed=dict(servers=servers, kitchen=kitchen, total=servers + kitchen),
    trays_12_45_13_25=trays,
)
(DER / "model_inputs.json").write_text(json.dumps(inputs, indent=2))

# ----------------------------------------------------------------- report
print(blk.to_string(index=False))
print(f"\nkiosk mean (blocks {busy.block.tolist()}): {kiosk_mean:.3f} min")
print("\nclass mix by period:\n", mix_tab, "\np_drink:", p_drink)
print("\nhandover fits:")
print(pd.DataFrame(fit_rows).round(3).to_string(index=False))
print(f"\nF vs D handover: F n={len(fx)} mean={fx.mean():.3f}; D n={len(dx)} mean={dx.mean():.3f};"
      f" MWU p={mwu.pvalue:.4f}; Welch p={welch.pvalue:.4f}")
print("\ncounter wait target by block:\n", tw.round(3).to_string(index=False))
print(f"all waits n={len(wall)} mean={wall.mean():.3f} sd={wall.std(ddof=1):.3f}")
print("staff", servers, kitchen, "trays", trays)
print("records:", len(B), "strict:", int(B.strict.sum()),
      "items:", B.item.value_counts(dropna=False).to_dict())
