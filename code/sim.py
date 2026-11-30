"""Discrete-event simulation of the BFC canteen lunch peak (12:30-13:30).

Stage 1: one kiosk line served by 4 self-service kiosks (order + pay).
Stage 2: one unified staff pool of N staff (servers and kitchen merged).
         Each order needs a handover (receipt read + plating, observed t2->t3)
         followed by back-of-house work b (staff-minutes per order, calibrated)
         during which the staff member is busy but the customer has left.

Time unit: minutes, t = 0 at 12:30.  Event-scheduling engine on a heap.
Common random numbers: every customer's attributes are generated up front from
dedicated streams, so all policies in a replication see identical customers.
"""
from __future__ import annotations

import heapq
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
INPUTS = json.loads((ROOT / "data" / "derived" / "model_inputs.json").read_text())
_CAL = ROOT / "data" / "derived" / "calibrated.json"
CAL = json.loads(_CAL.read_text()) if _CAL.exists() else {}
if CAL:
    INPUTS["kiosk_mean_min"] = CAL["kiosk_mean"]
    INPUTS["kiosk_cv"] = CAL["kiosk_cv"]

# event codes
ARR, K_END, K_DOWN, K_UP, H_END, W_END, STAFF = range(7)


@dataclass
class Params:
    arrivals_per_block: list = field(default_factory=lambda: list(INPUTS["arrivals_per_block"]))
    arrival_scale: float = 1.0
    initial_kiosk_queue: int = INPUTS["initial_kiosk_queue"]
    n_kiosks: int = INPUTS["n_kiosks"]
    kiosk_down: tuple | None = tuple(INPUTS["kiosk_down"])
    kiosk_mean: float = INPUTS["kiosk_mean_min"]
    kiosk_cv: float = INPUTS["kiosk_cv"]
    p_drink_early: float = INPUTS["p_drink_by_period"]["0-20"]
    p_drink_late: float = INPUTS["p_drink_by_period"]["20-60"]
    hand_F: tuple = (INPUTS["handover"]["F"]["gamma_shape"], INPUTS["handover"]["F"]["gamma_scale"])
    hand_D: tuple = (INPUTS["handover"]["D"]["gamma_shape"], INPUTS["handover"]["D"]["gamma_scale"])
    hand_dist: str = "gamma"        # 'gamma' (base) or 'lognorm' (sensitivity)
    hand_F_ln: tuple = (INPUTS["handover"]["F"]["lognorm_s"], INPUTS["handover"]["F"]["lognorm_scale"])
    hand_D_ln: tuple = (INPUTS["handover"]["D"]["lognorm_s"], INPUTS["handover"]["D"]["lognorm_scale"])
    back_work: float = CAL.get("back_work", 1.0)  # b, staff-min per order (calibrated)
    initial_counter_queue: int = 0  # not observed; 0 in base case
    n_init_in_service: int = 4      # kiosks in use at 12:30 (queue of 15 present -> all 4 busy)
    back_mode: str = "const"        # 'const': b per order; 'prop': b scaled by order's handover/mean
    p_drink_const: float | None = None  # if set, same drink share all hour (sensitivity)
    horizon: float = 60.0


@dataclass
class Policy:
    """schedule: list of (start_time, N); routing: 'FCFS' | 'DED' | 'FLEX'; q = express staff."""
    schedule: list
    routing: str = "FCFS"
    q: int = 0
    name: str = ""

    def staff_hours(self, horizon=60.0):
        pts = list(self.schedule) + [(horizon, 0)]
        return sum(n * (pts[i + 1][0] - pts[i][0]) for i, (t, n) in enumerate(pts[:-1])) / 60.0


def gen_customers(par: Params, seed: int):
    """Pre-generate all random inputs of one replication (CRN)."""
    ss = np.random.SeedSequence(seed)
    g_arr, g_kio, g_cls, g_hand, g_init = [np.random.default_rng(s) for s in ss.spawn(5)]
    times = []
    for b, m in enumerate(par.arrivals_per_block):
        n = g_arr.poisson(m * par.arrival_scale)
        times.append(np.sort(g_arr.uniform(10 * b, 10 * (b + 1), n)))
    times = np.concatenate(times)
    n_new = len(times)
    n_init_k = par.n_init_in_service           # in service at 12:30
    n_init_q = par.initial_kiosk_queue         # waiting at 12:30
    n_init_c = par.initial_counter_queue
    n = n_init_k + n_init_q + n_init_c + n_new
    # kiosk times: Gamma(mean, cv)
    shape = 1.0 / par.kiosk_cv ** 2
    ktime = g_kio.gamma(shape, par.kiosk_mean / shape, n)
    ktime[:n_init_k] *= g_init.uniform(0, 1, n_init_k)   # residual time of those in service
    arr = np.concatenate([np.zeros(n_init_k + n_init_q + n_init_c), times])
    # order class: the drink share was estimated by the time the customer JOINS THE
    # COUNTER (t1, Role B), so the class is assigned in simulate() at counter entry.
    # Here we only pre-draw the class uniform and both class-specific handover times
    # (same uniforms in every policy -> CRN).
    cls_u = g_cls.uniform(0, 1, n)
    u = g_hand.uniform(0, 1, n)
    if par.hand_dist == "lognorm":
        hand_f = stats.lognorm.ppf(u, par.hand_F_ln[0], scale=par.hand_F_ln[1])
        hand_d = stats.lognorm.ppf(u, par.hand_D_ln[0], scale=par.hand_D_ln[1])
    else:
        hand_f = stats.gamma.ppf(u, par.hand_F[0], scale=par.hand_F[1])
        hand_d = stats.gamma.ppf(u, par.hand_D[0], scale=par.hand_D[1])
    kind = np.array(["K"] * n_init_k + ["Q"] * n_init_q + ["C"] * n_init_c + ["N"] * n_new)
    return dict(arr=arr, ktime=ktime, cls_u=cls_u, hand_f=hand_f, hand_d=hand_d, kind=kind)


def simulate(par: Params, pol: Policy, cust: dict, trace=False):
    arr, ktime, kind = cust["arr"], cust["ktime"], cust["kind"]
    n = len(arr)
    is_d = np.zeros(n, dtype=bool)
    hand = np.full(n, np.nan)
    back = np.full(n, par.back_work)
    hm = INPUTS["handover"]["ALL"]["mean"]

    def classify(i, now):
        """Assign order class and handover time when customer i joins the counter (t1 = now)."""
        p = par.p_drink_const if par.p_drink_const is not None else \
            (par.p_drink_early if now < 20 else par.p_drink_late)
        is_d[i] = cust["cls_u"][i] < p
        hand[i] = cust["hand_d"][i] if is_d[i] else cust["hand_f"][i]
        if par.back_mode == "prop":
            back[i] = par.back_work * hand[i] / hm
    t1 = np.full(n, np.nan); t2 = np.full(n, np.nan); t3 = np.full(n, np.nan); tk = np.full(n, np.nan)
    ev, seq = [], 0

    def push(t, code, a=None, b=None):
        nonlocal seq
        heapq.heappush(ev, (t, seq, code, a, b)); seq += 1

    # ---- state
    kq = deque()
    kiosk_busy = [False] * par.n_kiosks
    kiosk_up = [True] * par.n_kiosks
    lines = {"A": deque(), "F": deque(), "D": deque()}
    staff = {}              # id -> dict(busy, leaving, pref)
    next_sid = 0
    busy_time = 0.0
    work_clear = 0.0          # time the last back work ends (all staff work done)
    overrun = 0.0             # staff-min worked by staff removed at 13:00 after their removal
    jobs = [] if trace else None   # (staff id, customer, start t2, end of back work)
    snap_times = [10, 20, 30, 40, 50, 60]
    kq_snap = []

    def staff_pref(sid_rank):
        if pol.routing == "FCFS":
            return ("A",)
        if pol.routing == "DED":
            return ("F",) if sid_rank < pol.q else ("D",)
        if pol.routing == "FLEX":
            return ("F", "D") if sid_rank < pol.q else ("D", "F")
        raise ValueError(pol.routing)

    def add_staff(k, now):
        nonlocal next_sid
        for _ in range(k):
            rank = sum(1 for s in staff.values() if not s["leaving"])
            staff[next_sid] = dict(busy=False, leaving=False, pref=staff_pref(rank))
            dispatch(next_sid, now)
            next_sid += 1

    def remove_staff(k, now):
        # leave the most recently added non-leaving staff; idle ones leave at once
        active = [s for s in staff if not staff[s]["leaving"]]
        for sid in sorted(active, reverse=True)[:k]:
            if staff[sid]["busy"]:
                staff[sid]["leaving"] = True
                staff[sid]["leave_at"] = now
            else:
                del staff[sid]

    def join_line(i):
        if pol.routing == "FCFS":
            lines["A"].append(i)
        else:
            lines["D" if is_d[i] else "F"].append(i)

    def dispatch(sid, now):
        s = staff[sid]
        if s["busy"] or s["leaving"]:
            return
        for ln in s["pref"]:
            if lines[ln]:
                i = lines[ln].popleft()
                t2[i] = now
                s["busy"] = True
                s["job"] = (i, now)
                push(now + hand[i], H_END, sid, i)
                return

    def dispatch_all(now):
        for sid in list(staff):
            if not staff[sid]["busy"]:
                dispatch(sid, now)

    def start_kiosk(now):
        for k in range(par.n_kiosks):
            if not kq:
                return
            if kiosk_up[k] and not kiosk_busy[k]:
                i = kq.popleft()
                tk[i] = now
                kiosk_busy[k] = True
                push(now + ktime[i], K_END, k, i)

    # ---- initial conditions
    idx_k = np.where(kind == "K")[0]
    for k, i in enumerate(idx_k):  # occupy the first kiosks
        tk[i] = 0.0; kiosk_busy[k] = True; push(ktime[i], K_END, k, i)
    for i in np.where(kind == "Q")[0]:
        kq.append(i)
    for i in np.where(kind == "C")[0]:
        t1[i] = 0.0; tk[i] = 0.0; classify(i, 0.0); join_line(i)
    for i in np.where(kind == "N")[0]:
        push(arr[i], ARR, None, i)
    if par.kiosk_down:
        push(par.kiosk_down[0], K_DOWN, 1, None)
        push(par.kiosk_down[1], K_UP, 1, None)
    for (t, nstaff) in pol.schedule:
        push(t, STAFF, nstaff, None)
    for ts in snap_times:
        push(ts - 1e-9, -1, None, None)   # snapshot just before block boundary

    # ---- event loop
    while ev:
        now, _, code, a, i = heapq.heappop(ev)
        if code == -1:
            kq_snap.append(len(kq)); continue
        if code == ARR:
            kq.append(i); start_kiosk(now)
        elif code == K_END:
            kiosk_busy[a] = False
            t1[i] = now; classify(i, now); join_line(i)
            start_kiosk(now); dispatch_all(now)
        elif code == K_DOWN:
            kiosk_up[a] = False
        elif code == K_UP:
            kiosk_up[a] = True; start_kiosk(now)
        elif code == H_END:
            t3[i] = now
            busy_time += hand[i] + back[i]
            push(now + back[i], W_END, a, None)
        elif code == W_END:
            s = staff[a]; s["busy"] = False
            work_clear = max(work_clear, now)
            if trace:
                jobs.append((a, s["job"][0], s["job"][1], now))
            if s["leaving"]:
                overrun += now - s["leave_at"]
                del staff[a]
            else:
                dispatch(a, now)
        elif code == STAFF:
            cur = sum(1 for s in staff.values() if not s["leaving"])
            if a > cur:
                add_staff(a - cur, now)
            elif a < cur:
                remove_staff(cur - a, now)
            dispatch_all(now)

    return dict(arr=arr, tk=tk, t1=t1, t2=t2, t3=t3, is_d=is_d, kind=kind, hand=hand, back=back,
                kq_snap=kq_snap, busy_time=busy_time, work_clear=work_clear, overrun=overrun, jobs=jobs)


TARGET_BLOCK_N = None


def metrics(res, pol: Policy, par: Params):
    kind, arr, tk, t1, t2, t3, d = (res[k] for k in ("kind", "arr", "tk", "t1", "t2", "t3", "is_d"))
    new = kind == "N"                     # customers arriving in [0,60): measured population
    T = (t3 - arr)[new]
    kw = (tk - arr)[new]
    cw = (t2 - t1)[new]
    out = dict(
        n=int(new.sum()),
        meanT=float(T.mean()),
        p90T=float(np.percentile(T, 90)),
        pT10=float((T > 10).mean()),
        meanKW=float(kw.mean()),
        meanCW=float(cw.mean()),
        meanT_F=float(T[~d[new]].mean()) if (~d[new]).any() else np.nan,
        meanT_D=float(T[d[new]].mean()) if d[new].any() else np.nan,
        meanCW_F=float(cw[~d[new]].mean()) if (~d[new]).any() else np.nan,
        meanCW_D=float(cw[d[new]].mean()) if d[new].any() else np.nan,
        clear=float(np.nanmax(t3)),                     # last customer served
        work_clear=float(res["work_clear"]),            # last back work finished
        staff_hours=pol.staff_hours(par.horizon),       # scheduled, 12:30-13:30 (decision cost)
    )
    # Staff time actually needed for the peak's orders: scheduled hours + time that staff
    # removed at 13:00 spend finishing their job + post-peak clearance, assuming the whole
    # 13:00-13:30 roster stays until the last back work of a peak order is finished.
    out["overrun_hours"] = res["overrun"] / 60.0
    out["post_peak_hours"] = pol.schedule[-1][1] * max(0.0, res["work_clear"] - par.horizon) / 60.0
    out["total_staff_hours"] = out["staff_hours"] + out["overrun_hours"] + out["post_peak_hours"]
    # utilisation on the same time base: all busy time / all on-duty time until work_clear
    out["util"] = float(res["busy_time"] / (60.0 * out["total_staff_hours"]))
    # counter wait by block of counter-join time (all customers, incl. initial) -> validation
    cw_all = t2 - t1
    blk = np.floor(t1 / 10)
    for b in range(6):
        m = blk == b
        out[f"cw_b{b}"] = float(cw_all[m].mean()) if m.any() else np.nan
    for j, q in enumerate(res["kq_snap"]):
        out[f"kq_{(j + 1) * 10}"] = q
    out["trays_15_55"] = int(((t3 >= 15) & (t3 < 55)).sum())
    # kiosk starts per block, as counted by the kiosk app: customers already at a kiosk
    # at 12:30 (kind K) and orders placed in the counter line at 12:30 (kind C) are not new starts
    new_start = (kind != "K") & (kind != "C")
    out["starts_per_block"] = [int(((tk >= 10 * b) & (tk < 10 * (b + 1)) & new_start).sum()) for b in range(6)]
    return out


def run(par: Params, pol: Policy, reps: int, seed0: int = 20261127):
    rows = []
    for r in range(reps):
        cust = gen_customers(par, seed0 + r)
        rows.append(metrics(simulate(par, pol, cust), pol, par))
    return rows


if __name__ == "__main__":
    import pandas as pd
    par = Params(back_work=1.3)
    for N in (9, 10, 11):
        df = pd.DataFrame(run(par, Policy([(0, N)]), 200))
        print(N, df[["meanT", "meanKW", "meanCW", "p90T", "util", "clear", "trays_15_55"]].mean().round(2).to_dict())
        print("   cw by block", df[[f"cw_b{b}" for b in range(6)]].mean().round(2).tolist(),
              "kq", df[[f"kq_{t}" for t in (10, 20, 30, 40, 50, 60)]].mean().round(1).tolist())
