"""Step 2 - Calibration.
(a) kiosk mean transaction time: unobserved -> least squares on the six observed
    kiosk-queue snapshots (12:40 ... 13:30), for kiosk CV in {0.5, 0.75, 1.0}.
(b) back-of-house work b (staff-min per order): match the tracked-sample-weighted
    mean counter wait of Role B (n=57) under the current pool N=10, FCFS.
Usage: python code/calibrate.py
"""
import json, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd
from sim import Params, Policy, run, INPUTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
R = 400
obs_q = np.array(INPUTS["kiosk_snapshots"][1:], float)          # 12:40..13:30
tgt = pd.read_csv(ROOT / "data" / "derived" / "target_wait_by_block.csv")
w_n = tgt["count"].values; w_obs = tgt["mean"].values
cw_tgt = INPUTS["counter_wait_all"]["mean"]; cw_ci = INPUTS["counter_wait_all"]["ci95"]

# (a) kiosk -------------------------------------------------------------
rows = []
for cv in (0.5, 0.75, 1.0):
    for m in np.round(np.arange(0.70, 1.001, 0.01), 2):
        par = Params(kiosk_mean=m, kiosk_cv=cv, back_work=1.0)
        df = pd.DataFrame(run(par, Policy([(0, 10)]), R))
        sq = df[[f"kq_{t}" for t in (10, 20, 30, 40, 50, 60)]].mean().values
        rows.append(dict(cv=cv, mean=m, sse=float(((sq - obs_q) ** 2).sum()),
                         **{f"q{t}": v for t, v in zip((10, 20, 30, 40, 50, 60), sq)}))
K = pd.DataFrame(rows); K.to_csv(OUT / "calib_kiosk_grid.csv", index=False)
best = K.loc[K.groupby("cv").sse.idxmin()]
print("observed kiosk queue:", obs_q.tolist()); print(best.round(2).to_string(index=False))
b0 = K.loc[K.sse.idxmin()]                     # (cv, mean) with the smallest SSE on the grid
base_cv, km = float(b0.cv), float(b0["mean"])
# range of kiosk means whose SSE is within 25% of the minimum (reported as plausible band)
kb = K[(K.cv == base_cv) & (K.sse <= 1.25 * K[K.cv == base_cv].sse.min())]["mean"]
print(f"kiosk cv={base_cv} mean={km}  band: [{kb.min()}, {kb.max()}]")

# (b) back-of-house work -------------------------------------------------
rows = []
for b in np.round(np.arange(1.20, 1.701, 0.025), 2):
    par = Params(kiosk_mean=km, kiosk_cv=base_cv, back_work=b)
    df = pd.DataFrame(run(par, Policy([(0, 10)]), R))
    blk = df[[f"cw_b{i}" for i in range(6)]].mean().values
    rows.append(dict(b=b, weighted_cw=float((blk * w_n).sum() / w_n.sum()),
                     **{f"cw_b{i}": v for i, v in enumerate(blk)},
                     trays=float(df.trays_15_55.mean()), meanT=float(df.meanT.mean())))
Bg = pd.DataFrame(rows); Bg.to_csv(OUT / "calib_b_grid.csv", index=False)
print(Bg.round(3).to_string(index=False))
b_hat = float(np.interp(cw_tgt, Bg.weighted_cw, Bg.b))
b_lo = float(np.interp(cw_ci[0], Bg.weighted_cw, Bg.b)); b_hi = float(np.interp(cw_ci[1], Bg.weighted_cw, Bg.b))
print(f"target {cw_tgt:.3f} CI {cw_ci} -> b = {b_hat:.3f}  [{b_lo:.3f}, {b_hi:.3f}]")
cal = dict(kiosk_mean=km, kiosk_band=[float(kb.min()), float(kb.max())], kiosk_cv=base_cv,
           back_work=round(b_hat, 2), back_work_band=[round(b_lo, 2), round(b_hi, 2)])
(ROOT / "data" / "derived" / "calibrated.json").write_text(json.dumps(cal, indent=2))
print(cal)
