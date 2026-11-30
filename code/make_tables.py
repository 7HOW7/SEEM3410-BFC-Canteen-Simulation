"""Step 8 - LaTeX tables for the report, generated directly from out/tables/*.csv,
plus the alternative-target analysis (alt_targets.csv) computed from E1.
Usage: python code/make_tables.py
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, REP = ROOT / "out" / "tables", ROOT / "report"


def pm(m, h, d=2):
    return f"{m:.{d}f}\\,$\\pm$\\,{h:.{d}f}"


def sgn(m, h, d=2):
    return f"${m:+.{d}f}$\\,$\\pm$\\,{h:.{d}f}"


# ---- staffing table (E1)
E1 = pd.read_csv(TAB / "E1_staffing.csv")
E1["sch"] = E1.policy.str.replace("FCFS ", "")
E1["meets"] = E1.pT10 + E1.pT10_hw <= 0.10          # upper 95% CI rule
keep = ["9/9", "10/9", "10/10", "9/11", "11/9", "9/12", "10/11", "11/10", "11/11", "12/12"]
rows = []
for s_ in keep:
    r = E1[E1.sch == s_].iloc[0]
    tag = " (current)" if s_ == "10/10" else (" (recomm.)" if s_ == "10/11" else "")
    d = "--" if s_ == "10/10" else sgn(r.d_meanT, r.d_meanT_hw)
    mk = "$^\\dagger$" if r.meets else "\\phantom{$^\\dagger$}"
    rows.append(f"{s_}{tag} & {r.staff_hours:.1f} & {r.total_staff_hours:.2f} & {pm(r.meanT, r.meanT_hw)} & "
                f"{r.meanCW:.2f} & {pm(100*r.pT10, 100*r.pT10_hw, 1)}{mk} & {100*r.util:.0f} & {d} \\\\")
(REP / "tab_staffing.tex").write_text(
    "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
    "\\makecell[l]{Schedule\\\\$N_1/N_2$} & \\makecell{Sched.\\\\staff-h} & \\makecell{Total\\\\staff-h} & "
    "\\makecell{Mean $T$\\\\(min)} & \\makecell{Counter\\\\wait} & \\makecell{$T>10$\\\\(\\%)} & "
    "\\makecell{Util.\\\\(\\%)} & \\makecell{$\\Delta$ mean $T$\\\\vs 10/10} \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- routing table (E2) at the recommended staffing 10/11
E2 = pd.read_csv(TAB / "E2_routing.csv")
E2 = E2[E2.staffing == "10/11"]
lab = {"FCFS": "Single line, FCFS (reference)", "DED q=1": "Dedicated express, $q=1$",
       "DED q=2": "Dedicated express, $q=2$", "DED q=3": "Dedicated express, $q=3$",
       "FLEX q=1": "Flexible express, $q=1$", "FLEX q=2": "Flexible express, $q=2$",
       "FLEX q=3": "Flexible express, $q=3$"}
rows = []
for _, r in E2.iterrows():
    k = r.policy.replace("10/11 ", "")
    if k not in lab:
        continue
    d = "--" if k == "FCFS" else sgn(r.d_meanT, r.d_meanT_hw, 3 if abs(r.d_meanT) < 1 else 2)
    rows.append(f"{lab[k]} & {r.meanT:.2f} & {r.meanT_F:.2f} & {r.meanT_D:.2f} & "
                f"{100*r.pT10:.1f} & {d} \\\\")
(REP / "tab_routing.tex").write_text(
    "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
    "Routing (staffing 10/11) & \\makecell{Mean $T$\\\\all} & \\makecell{Mean $T$\\\\food-only} & "
    "\\makecell{Mean $T$\\\\with drink} & \\makecell{$T>10$\\\\(\\%)} & \\makecell{$\\Delta$ mean $T$\\\\vs FCFS} \\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- sensitivity table
S = pd.read_csv(TAB / "sensitivity.csv")
short = {
    "Base case": "Base case",
    "Arrivals -10%": "Demand $-10\\%$",
    "Arrivals +10%": "Demand $+10\\%$",
    "Kiosk CV = 1.0 (mean 0.87)": "Kiosk time CV 1.0 (mean 0.87)",
    "Initial counter queue = 5": "5 orders at counter at 12:30",
    "Back work prop. to handover": "Back work $\\propto$ handover",
    "Constant drink share (0.72)": "Constant drink share 0.72",
    "Handover lognormal (fitted)": "Handover lognormal",
    "What-if: 5 kiosks": "What-if: 5 kiosks",
}


def name(s):
    """Short LaTeX label for a scenario string written by sensitivity.py."""
    if s in short:
        return short[s]
    m = re.fullmatch(r"Back work b = ([\d.]+)", s)
    if m:
        return f"Back work $b={m[1]}$"
    m = re.fullmatch(r"Kiosk mean = ([\d.]+) \(upper bound\)", s)
    if m:
        return f"Kiosk mean {m[1]} (approx.\\ bound)"
    m = re.fullmatch(r"Joint low: arrivals -5%, b = ([\d.]+)", s)
    if m:
        return f"Joint: demand $-5\\%$, $b={m[1]}$"
    m = re.fullmatch(r"Joint high: arrivals \+5%, b = ([\d.]+), kiosk ([\d.]+)", s)
    if m:
        return f"Joint: demand $+5\\%$, $b={m[1]}$, kiosk {m[2]}"
    m = re.fullmatch(r"C-consistent: arrivals x([\d.]+), b = ([\d.]+)", s)
    if m:
        return f"Matched to Role C trays: demand $\\times{m[1]}$, $b={m[2]}$"
    raise ValueError(s)


rows = []
for _, r in S.iterrows():
    m0 = "$^\\dagger$" if r.base_pT10 + r.base_pT10_hw <= 0.10 else "\\phantom{$^\\dagger$}"
    m1 = "$^\\dagger$" if r.rec_pT10 + r.rec_pT10_hw <= 0.10 else "\\phantom{$^\\dagger$}"
    rows.append(f"{name(r.scenario)} & {pm(100*r.base_pT10, 100*r.base_pT10_hw, 1)}{m0} & "
                f"{pm(100*r.rec_pT10, 100*r.rec_pT10_hw, 1)}{m1} & {sgn(r.d_meanT, r.d_meanT_hw)} & {r.needed} \\\\")
(REP / "tab_sensitivity.tex").write_text(
    "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{6.0cm}cccc@{}}\n\\toprule\n"
    "Scenario & \\makecell{$T>10$ (\\%)\\\\current 10/10} & \\makecell{$T>10$ (\\%)\\\\recomm. 10/11} & "
    "\\makecell{$\\Delta$ mean $T$\\\\10/11 $-$ 10/10} & \\makecell{Least\\\\schedule} \\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- alternative service targets, from the E1 grid (R = 1,000 each)
alt = []
for lab_, col, thr in [("P(T>10) <= 5%", "pT10", 0.05), ("P(T>10) <= 10% (base)", "pT10", 0.10),
                       ("P(T>10) <= 15%", "pT10", 0.15), ("P(T>10) <= 20%", "pT10", 0.20),
                       ("mean T <= 5 min", "meanT", 5.0), ("mean T <= 6 min", "meanT", 6.0),
                       ("mean T <= 7 min", "meanT", 7.0)]:
    ok = E1[E1[col] + E1[col + "_hw"] <= thr].sort_values(["staff_hours", col])   # upper 95% CI rule
    r = ok.iloc[0]
    alt.append(dict(target=lab_, least_staff_hours=r.staff_hours, schedule=r.sch,
                    meanT=r.meanT, pT10=r.pT10))
A = pd.DataFrame(alt); A.to_csv(TAB / "alt_targets.csv", index=False)
print(A.round(3).to_string(index=False))
print("tables written")
