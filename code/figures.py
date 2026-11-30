"""Step 7 - Report figures (reads data/derived and out/tables only; no simulation).
All figures are drawn at the printed width W and 11-pt text (see plotstyle.py).
Usage: python code/figures.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import plotstyle as ps
from plotstyle import W
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DER, TAB, FIG = ROOT / "data" / "derived", ROOT / "out" / "tables", ROOT / "out" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
IN = json.loads((DER / "model_inputs.json").read_text())
HHMM = ["12:30", "12:40", "12:50", "13:00", "13:10", "13:20", "13:30"]
T0, T1 = np.arange(0, 61, 10), HHMM
SPARSE = (np.arange(0, 61, 20), ["12:30", "12:50", "13:10", "13:30"])

# ---------------------------------------------------------------- Fig 2: inputs
blk = pd.read_csv(DER / "kiosk_blocks.csv")
B = pd.read_csv(DER / "counter_records.csv")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
a = ax[0]
x = np.arange(6) * 10 + 5
a.bar(x - 2.1, blk.arrivals_est, width=4, color=ps.BLUE, label="Arrivals (flow balance)")
a.bar(x + 2.1, blk.kiosk_starts, width=4, color=ps.ORANGE, label="Kiosk starts")
a.set_xticks(*SPARSE); a.set_ylabel("Customers per 10 min"); a.set_ylim(0, 88)
a.set_title("(a) Demand, Role A"); a.legend(loc="upper left", ncol=1)
a = ax[1]
xs = np.linspace(0, 4.5, 200)
for c, col, lab in [("F", ps.AQUA, "Food only"), ("D", ps.BLUE, "With drink")]:
    v = np.sort(B[B.cls == c].handover.dropna().values)
    a.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=col, lw=1.6)
    h = IN["handover"][c]
    a.plot(xs, stats.gamma.cdf(xs, h["gamma_shape"], scale=h["gamma_scale"]), color=col, ls="--", lw=1.6)
    a.plot(xs, stats.lognorm.cdf(xs, h["lognorm_s"], scale=h["lognorm_scale"]), color=col, ls=":", lw=1.6)
a.set_xlabel("Handover time $t_3-t_2$ (min)"); a.set_ylabel("Cumulative fraction")
a.set_title("(b) Handover time, Role B")
nF, nD = IN["handover"]["F"]["n"], IN["handover"]["D"]["n"]
h1 = [Line2D([], [], color=ps.AQUA, lw=2), Line2D([], [], color=ps.BLUE, lw=2)]
l1 = a.legend(h1, [f"Food only, n={nF}", f"With drink, n={nD}"], loc="lower right")
a.add_artist(l1)
h2 = [Line2D([], [], color=ps.INK2, lw=1.6), Line2D([], [], color=ps.INK2, lw=1.6, ls="--"),
      Line2D([], [], color=ps.INK2, lw=1.6, ls=":")]
a.legend(h2, ["Data", "Gamma fit", "Lognormal fit"], loc="center right")
ps.save(fig, FIG / "fig_inputs")

# ---------------------------------------------------------------- Fig 3: validation
V = pd.read_csv(TAB / "validation_counter_wait.csv")
Q = pd.read_csv(TAB / "validation_kiosk.csv")
fig, ax = plt.subplots(1, 2, figsize=(W, 3.0))
a = ax[0]
xb = np.arange(6) * 10 + 5
a.fill_between(xb, V.band_lo, V.band_hi, color=ps.BLUE, alpha=0.18, lw=0, label="Model 95% band")
a.plot(xb, V.sim_mean, color=ps.BLUE, marker="o", label="Model mean")
a.plot(xb, V.obs_mean, color=ps.OBS, marker="s", ls="none", label="Observed")
a.set_xticks(*SPARSE); a.set_ylabel("Counter wait (min)"); a.set_ylim(0, 6.5)
a.set_title("(a) Counter wait by joining time, Role B")
a = ax[1]
xt = np.arange(1, 7) * 10
a.fill_between(xt, Q.q_lo, Q.q_hi, color=ps.BLUE, alpha=0.18, lw=0)
a.plot(xt, Q.sim_queue, color=ps.BLUE, marker="o")
a.plot(xt, Q.obs_queue, color=ps.OBS, marker="s", ls="none")
a.set_xticks(*SPARSE); a.set_ylabel("People in kiosk line"); a.set_ylim(0, 30)
a.set_title("(b) Kiosk line snapshots, Role A")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
ps.save(fig, FIG / "fig_validation")

# ---------------------------------------------------------------- Fig 4: trade-off
E1 = pd.read_csv(TAB / "E1_staffing.csv")
E1["even"] = E1.N1 == E1.N2
fig, ax = plt.subplots(1, 2, figsize=(W, 3.5))
for a, col, ylab, title, k in [(ax[0], "meanT", "Mean time $T$ (min)", "(a) Mean time in system", 1),
                               (ax[1], "pT10", "Customers with $T>10$ min (%)", "(b) Share over 10 min", 100)]:
    a.scatter(E1.staff_hours, E1[col] * k, s=14, color="#a8a8a8", zorder=2, label="Other schedules $N_1/N_2$")
    ev = E1[E1.even].sort_values("staff_hours")
    a.errorbar(ev.staff_hours, ev[col] * k, yerr=ev[col + "_hw"] * k, color=ps.BLUE, marker="o", ms=5,
               capsize=2, lw=2, zorder=3, label="Constant $N$ (95% CI)")
    fr = E1.groupby("staff_hours")[col].min().reset_index()
    a.plot(fr.staff_hours, fr[col] * k, color=ps.ORANGE, lw=1.4, ls="--", zorder=2,
           label="Best per staff-hours")
    for lab, (n1, n2), off in [("current 10/10", (10, 10), (8, 10)), ("recomm. 10/11", (10, 11), (10, 4))]:
        r = E1[(E1.N1 == n1) & (E1.N2 == n2)].iloc[0]
        a.scatter([r.staff_hours], [r[col] * k], s=80, facecolor="none", edgecolor=ps.INK, lw=1.5, zorder=4)
        a.annotate(lab, (r.staff_hours, r[col] * k), xytext=off, textcoords="offset points", color=ps.INK)
    a.set_xlabel("Staff-hours, 12:30–13:30"); a.set_ylabel(ylab); a.set_title(title)
    a.set_xticks(np.arange(8, 13.1, 1))
ax[1].axhline(10, color=ps.INK2, lw=1, ls=":"); ax[1].text(8.0, 11.5, "target 10%", color=ps.INK2)
ax[1].set_ylim(0, 62); ax[0].set_ylim(3, 13.8)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, handlelength=1.2,
           columnspacing=1.0)
ps.save(fig, FIG / "fig_tradeoff")

# ---------------------------------------------------------------- Fig 5: threshold
T = pd.read_csv(TAB / "threshold_arrivals.csv")
need = T[T.pT10 + T.pT10_hw <= 0.10].groupby("arrival_scale").staff_hours.min().reset_index()  # upper 95% CI rule
ALT = json.loads((DER / "calibrated_alt_C.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(W, 2.55))
a = ax[0]
a.step(need.arrival_scale * 100, need.staff_hours, where="mid", color=ps.BLUE, marker="o")
a.axvline(100, color=ps.INK2, ls=":", lw=1)
a.set_xlabel("Demand (% of 27 Nov)"); a.set_ylabel("Staff-hours needed")
a.set_title("(a) Least staffing meeting target"); a.set_yticks(np.arange(9, 12.6, 0.5))
a.set_xlim(78, 122); a.set_ylim(8.8, 12.7)
a.axvspan(112.5, 122, color="#d9d9d9", alpha=0.6, lw=0)
a.text(117.2, 11.0, "not met\nwith 4\nkiosks", ha="center", va="center", color=ps.INK)
a = ax[1]
for sch, col in [("10/10", ps.BLUE), ("10/11", ps.ORANGE), ("11/11", ps.AQUA)]:
    s = T[T.schedule == sch]
    a.plot(s.arrival_scale * 100, s.pT10 * 100, color=col, marker="o", ms=4, label=sch)
a.axhline(10, color=ps.INK2, ls=":", lw=1); a.axvline(100, color=ps.INK2, ls=":", lw=1)
a.set_xlabel("Demand (% of 27 Nov)"); a.set_ylabel("Share with $T>10$ min (%)")
a.set_title("(b) Tail vs demand"); a.legend(loc="upper left")
ps.save(fig, FIG / "fig_threshold")
print("figures written:", sorted(f.name for f in FIG.glob("*.pdf")))
