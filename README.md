# BFC canteen lunch-peak simulation — reproducibility package

SEEM3410 team project: Fahim Bin Islam (1155183716), Orson Chiang (1155195259), Zhai Haoxi (1155233109).

## Requirements
- Python 3.10 or newer (tested with Python 3.13)
- numpy, scipy, pandas, openpyxl, matplotlib (tested: numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2)
- Optional, to rebuild the PDF: a LaTeX distribution with `latexmk`/`pdflatex`

```
pip install numpy scipy pandas openpyxl matplotlib
```

## Run
From this folder:
```
python code/run_all.py          # about 20 minutes on one core
cd report && latexmk -pdf report.tex   # optional: rebuild the report PDF
```
`run_all.py` runs the steps below in order. Each step can also be run on its own.

| Step | Script | Output |
|---|---|---|
| 1 | `code/data_prep.py` | reads `data/raw/*.xlsx`; writes the cleaned records, arrival estimates, class mix and Gamma fits to `data/derived/` (`model_inputs.json`) |
| 2 | `code/calibrate.py` | kiosk mean/CV from the kiosk-queue snapshots; back-of-house work `b` from the observed counter wait; writes `data/derived/calibrated.json` |
| 2b | `code/verify.py` | eight verification tests (conservation, time ordering, FCFS, staff capacity, class timing, seeds/CRN, staff-time bookkeeping, Erlang-C check); writes `out/tables/verification.csv` and stops the run if any test fails |
| 3 | `code/calibrate_alt.py` | alternative joint calibration (demand scale and `b`) that also reproduces Role C's 126 trays; writes `data/derived/calibrated_alt_C.json` |
| 4 | `code/validate.py` | validation tables `out/tables/validation_*.csv|json` |
| 5 | `code/experiments.py` | E1 staffing grid (`out/tables/E1_staffing.csv`) and E2 routing (`E2_routing.csv`) |
| 6 | `code/sensitivity.py` | sensitivity scenarios incl. lognormal handover, joint and Role-C scenarios (`sensitivity.csv`) and demand sweep (`threshold_arrivals.csv`) |
| 7 | `code/kiosk_bottleneck.py` | 4 vs 5 kiosks at 110-120% demand (`kiosk_bottleneck.csv`) |
| 8 | `code/figures.py` | all report figures (`out/figs/`), drawn at printed size with 11-pt text |
| 9 | `code/make_tables.py` | LaTeX tables in `report/` and `out/tables/alt_targets.csv`, generated from the CSVs |

`code/sim.py` holds the discrete-event simulation (event-scheduling engine, routing rules, statistics).

## Model conventions
- Order class (food-only vs with drink) is assigned when the customer joins the counter (t1), the same time base used to estimate the class shares from Role B. Class and handover uniforms are drawn before the run (CRN).
- `staff_hours` = scheduled hours 12:30-13:30 (decision cost). `total_staff_hours` = scheduled + time staff removed at 13:00 spend finishing their job + post-peak clearance with the whole 13:00-13:30 roster staying until the last back work ends (upper bound). `util` = total busy time / total staff time on the same basis.
- Decision rule: a schedule meets the service target only if the upper end of the two-sided 95% CI of P(T > 10 min) is <= 10%.
- The unified pool is an equivalent-capacity approximation of the combined counter and kitchen staff.

## Seeds and configuration
- Replication `r` uses `numpy.random.SeedSequence(20261127 + r)`, which is spawned into separate streams for arrivals, kiosk times, order class, handover times and initial residual times (common random numbers across all policies).
- Replications: 1,000 per scenario (E1, E2, validation, sensitivity, least-schedule search, demand sweep); 300 (kiosk) and 400 (`b`) per grid point in calibration; `verify.py` uses seeds 20261127+r (r < 40) and 99+r (Erlang-C check).
- Validation sub-sampling uses `numpy.random.default_rng(7)`; the parametric-bootstrap K-S tests in `data_prep.py` use `default_rng(11)` (500 resamples).
- Replications: 300 per grid point in `calibrate_alt.py`; 500 per point in `kiosk_bottleneck.py`.
- Calibrated values used in the report: kiosk mean 0.89 min, kiosk CV 0.5, `b` = 1.45 staff-min per order; Role-C-consistent alternative: demand x0.81, `b` = 1.81.

## Data
`data/raw/` contains the three original field workbooks (Friday 27 Nov 2026, 12:30–13:30): Role A (kiosk starts and kiosk queue), Role B (counter timestamps t1/t2/t3) and Role C (staffing and tray counts). They are not modified; all cleaning is done in `data_prep.py`, and every rule is documented in its comments and in Section 2 of the report.
