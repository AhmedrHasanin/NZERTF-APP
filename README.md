# NZERTF stochastic techno-economic study

Monte Carlo and Sobol study of the 10.24 kWp PV array of the NIST Net-Zero Energy Residential Test Facility.
Outputs: annual energy, annual bill, 25-year NPV and LCOE. Pxx means the value exceeded with xx% probability.

## Layout
- `config.yaml` all inputs with their labels (measured, public with source, paper, assumption)
- `src/` code: `data_io` (loading, time alignment), `pv_model`, `site_adapt`, `demand`, `inputs`, `banks`, `mc` (engine and Sobol), `run_all`
- `tests/` validation targets of the earlier report and Monte Carlo checks (`pytest`)
- `report/` LaTeX source (`main.tex`), table generator and figures; `main.pdf` is the report
- `app/app.py` interactive app
- `outputs/` intermediate results and `results.json`

## Setup
Python 3.11 or newer. Put the NIST and PVGIS files in `data/raw` (names as in `config.yaml`), then
`pip install -r requirements.txt`.

## Run
- Everything, from raw data to PDF and tests (about 25 s): `./run_pipeline.sh`
- App: `streamlit run app/app.py`
  - choose which inputs are random, the weather years, the price-change window, block length, capex shift, discount and credit ranges, netting mode and runs
  - "Load saved results" shows `outputs/mc_main.npz`; "Re-run" repeats the Monte Carlo (10,000 runs take about 1 s on a laptop)
  - Sobol indices on demand (N = 2048 takes a few seconds); CSV and figure export in the Export tab

## Method in one paragraph
The model is a deterministic map from uniform random numbers to the outputs, so one code path serves plain Monte Carlo (fixed seed 20260121),
Sobol indices (Saltelli first order, Jansen total order, bootstrap intervals) and the app. Weather comes from 11 ERA5 years scaled by a bootstrapped site factor,
demand from analog measured days, the price path from a block bootstrap of 30 real annual changes, and capex from a lognormal through the LBNL P20/P50/P80.
Modelling options were picked by cross validation and the simplest one that did not clearly lose was kept. See the report for details and limitations.

## Known gaps
EIA prices for 2021 to 2023 were not available; the credit-share range rests on few public prices; capex uses 2024 installs; the demand data come from a house with a fixed occupancy schedule.
