"""Reproduce every number, table and figure in the report (about 20 minutes on one core).
Usage (from the package root):  python code/run_all.py
"""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for step in ["data_prep.py", "calibrate.py", "verify.py", "calibrate_alt.py", "validate.py", "experiments.py",
             "sensitivity.py", "kiosk_bottleneck.py", "figures.py", "make_tables.py"]:
    print(f"=== {step}", flush=True)
    subprocess.run([sys.executable, str(HERE / step)], check=True)
print("done: see out/tables, out/figs, report/")
