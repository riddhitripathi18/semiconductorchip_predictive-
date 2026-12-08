# AI-Powered Predictive Verification Platform

> **Status:** Initial setup (skeleton only — results and benchmarks will go here once the pipeline is running).

A local ML tool for hardware verification engineers that:
1. **Ranks regression tests** by failure likelihood so bugs are caught earlier (shorter time-to-first-failure).
2. **Clusters failing simulation logs** by likely root cause to reduce duplicate debugging.
3. **Explains rankings** in plain terms using local feature attributions.

## Results
_TBD after baseline and LightGBM evaluation._

## Method
- **Target RTL:** Open-source RISC-V core (TBD: PicoRV32 or Ibex)
- **Simulation:** Verilator + cocotb (local)
- **Data generation:** Automated RTL mutation injection + git bug-fix history
- **Models:** Learning-to-rank (LightGBM) + log embedding clustering, evaluated against recently-failed-first and changed-module coverage baselines (split strictly by mutant/commit to prevent leakage)

## Repo Structure
- `rtl/` — Vendored open-source RISC-V core (pinned commit)
- `tests/` — cocotb Python testbenches
- `mutation/` — RTL mutant generator
- `runner/` — Regression runner and simulation log parser
- `data/` — Generated datasets and logs (gitignored)
- `ml/` — Feature engineering, baselines, ranking model, clustering, explainability
- `app/` — Streamlit dashboard
- `notebooks/` — Exploratory analysis

## Setup & Reproduction
_Setup steps for Verilator, cocotb, and Python dependencies will be documented here once verified._

## Limitations
_TBD — will document honest failure cases, leakage checks, and synthetic-mutant vs. real-bug gaps._
