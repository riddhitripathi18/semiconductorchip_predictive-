# AI-Powered Predictive Verification Platform

A 100% local ML platform for hardware verification engineers that:
1. **Prioritizes regression tests** by failure likelihood to shorten Time-to-First-Failure (TTFF).
2. **Clusters failing simulation logs** by likely root cause across multi-bug regressions.
3. **Explains rankings** in plain English (via LightGBM TreeSHAP `pred_contrib`) and localizes suspicious RTL regions.

![System Architecture](architecture.png)

---

## Results (Held-Out Test & Multi-Bug Splits)

Evaluated on **PicoRV32** (`49` `cocotb` tests × `2` seeds across `90` single-bug + `25` multi-bug Verilator simulations = `231` runs, `11,319` test executions, `0` build errors, `0` flaky pairs).

### 1. Regression Test Prioritization (`split='test'`, `16` failing commits: `11` focused, `5` broad)

| Method | All (`n=16`) Runs [95% CI] | Focused (`n=11`) Runs | Focused Recall@10% | Focused Recall@20% | Broad (`n=5`) Runs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `default_order` | `18.44` `[11.50, 25.56]` | `26.36` | `0.0%` | `9.1%` | `1.00` |
| `random_expected` | `11.85` `[7.12, 16.32]` | `16.73` | `12.5%` | `20.4%` | `1.10` |
| `recent_fail_first` | `8.62` `[3.94, 14.06]` | `12.09` | `21.4%` | `36.4%` | `1.00` |
| **`changed_region_cov`** | **`2.50`** `[1.06, 4.88]` | **`3.09`** | **`76.6%`** | **`90.9%`** | `1.20` |
| **`lgbm_ranker`** | **`2.81`** `[1.06, 4.94]` | **`3.64`** | **`63.0%`** | **`79.5%`** | `1.00` |

- **Honest verdict:** Both `changed_region_cov` and `lgbm_ranker` beat `recent_fail_first` (`8.62`), `random_expected` (`11.85`), and `default_order` (`18.44`). However, **`lgbm_ranker` does not beat the `changed_region_cov` heuristic** (`2.81` vs. `2.50` runs, heavily overlapping 95% CIs). With exact baseline line-to-test coverage available and `28` failing training commits, deterministic coverage overlap already captures most of the prioritization signal, while LightGBM over-splits on continuous runtime/history features.

### 2. Multi-Bug Failure-Log Clustering (`split='multi_eval'`, `25` commits)

| Method | All (`n=25`) ARI [95% CI] | All NMI | Unambiguous 2-Cause (`n=11`) ARI [95% CI] | Unambiguous NMI |
| :--- | :---: | :---: | :---: | :---: |
| `single_cluster_trivial` | `0.000` `[0.000, 0.000]` | `0.000` | `0.000` `[0.000, 0.000]` | `0.000` |
| `signature_only` (baseline) | `0.310` `[0.128, 0.503]` | `0.393` | `0.582` `[0.227, 0.909]` | `0.664` |
| `tfidf_log_text` | `0.334` `[0.160, 0.516]` | `0.410` | `0.644` `[0.350, 0.902]` | `0.705` |
| `signature_plus_coverage` | `0.364` `[0.218, 0.515]` | `0.478` | **`0.709`** `[0.471, 0.926]` | **`0.778`** |
| `coverage_only` | **`0.375`** `[0.229, 0.524]` | **`0.486`** | **`0.709`** `[0.471, 0.926]` | **`0.778`** |

- **Honest verdict:** `single_cluster_trivial` scores `0.000` ARI because evaluation uses multi-bug commits rather than single-bug commits (avoiding the trivial `F1 = 1.00` trap). Adding failing-test RTL coverage improves mean ARI over `signature_only` (`0.310` $\rightarrow$ `0.364` all, `0.582` $\rightarrow$ `0.709` unambiguous), though `coverage_only` (`0.375`) slightly edges `signature_plus_coverage` (`0.364`) overall and CIs overlap on `n=25`.

### 3. Bonus: Ochiai RTL Region Bug Localization (`split='test'`, 7 active regions; chance Top-1 = `14.3%`, Top-3 = `42.9%`)
- **All (`n=16`):** Top-1 = **`50.0%`**, Top-3 = **`81.2%`**
- **Focused (`n=11`):** Top-1 = **`63.6%`**, Top-3 = **`90.9%`**
- **Broad (`n=5`):** Top-1 = **`20.0%`**, Top-3 = **`60.0%`**

---

## Method & Leakage Safeguards

- **Target RTL:** Vendored [PicoRV32](rtl/picorv32/picorv32.v) at pinned commit `ef203c2b0a3fb793280f5114941416c425c5b461` (`ISC` license), partitioned into 7 active functional regions (`memory_interface`, `instruction_decoder`, `alu_and_next_pc`, `register_file`, `fsm_fetch_decode`, `fsm_exec_shift`, `fsm_lsu_misalign`).
- **Simulation & Coverage:** `Verilator 5.054` + `cocotb 2.1.0` running 49 RV32I & corner-case tests ([test_isa_suite.py](tests/test_isa_suite.py)) with `--coverage-line`.
- **Mutation Strategy:** [mutate.py](mutation/mutate.py) & [run_campaign.py](mutation/run_campaign.py) inject `90` stratified single-bug edits (with `46` undetected, `30` focused, `14` broad) plus `25` smart multi-bug commits pairing distinct-region failing bugs.
- **Zero-Leakage Rules ([dataset.py](ml/dataset.py)):**
  - Strict chronological **commit-level splits** (`54` train / `36` test single-bug commits; `25` `multi_eval` commits isolated from ranking).
  - Baseline coverage is collected **once** on unmodified RTL before any mutant runs.
  - All historical fail-rate and runtime features are computed **past-only** (`commit_order < t`) and verified automatically at `commit_order == 1`.

---

## Setup & Reproduction

### Prerequisites
- **Linux / WSL2 (recommended):** `sudo apt install verilator make g++ python3 python3-venv git`
- **Windows Native (tested on this repo):** MSYS2 UCRT64 (`verilator 5.054`, `gcc 16.2.0`, `make 4.4.1`, `cocotb 2.1.0`) for simulation + Python `3.12+` for ML/dashboard.
- Install Python dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Reproduce Everything
- **Fast ML & evaluation reproduction (`~5s`, from saved Verilator runs in `data/`):**
  ```bash
  python run_pipeline.py
  ```
- **Full simulation + ML reproduction (`~11m`, reruns Verilator baseline + 115 mutants):**
  ```bash
  python run_pipeline.py --with-sim
  ```
- **Launch the interactive Streamlit dashboard:**
  ```bash
  streamlit run app/dashboard.py
  ```

---

## Repo Structure
- [rtl/](rtl/README.md) — Vendored PicoRV32 core (pinned commit)
- [tests/](tests/test_isa_suite.py) — Pure-Python RV32I assembler (`rv32_asm.py`), shared Verilator/cocotb helpers (`tb_helpers.py`), smoke test, and 49-test suite
- [runner/](runner/run_regression.py) — Batch/coverage regression runner (`run_regression.py`) & `SystemC::Coverage-3` parser (`coverage.py`)
- [mutation/](mutation/run_campaign.py) — Stratified RTL mutation injector (`mutate.py`) & parallel campaign runner (`run_campaign.py`)
- `data/` — Generated Parquet tables, logs, coverage, and manifests (gitignored)
- [ml/](ml/ranker.py) — Leakage-safe dataset builder (`dataset.py`), baselines & bootstrap CIs (`baselines.py`), LightGBM ranker (`ranker.py`), TreeSHAP explainer & localization (`explain.py`), and multi-bug clustering (`cluster_logs.py`)
- [app/dashboard.py](app/dashboard.py) — Local Streamlit dashboard
- [run_pipeline.py](run_pipeline.py) — One-command reproduction entrypoint

---

## Limitations
1. **Small held-out failure sample (`n=16` failing test commits, `n=25` multi-bug commits):** Bootstrap 95% confidence intervals remain wide, preventing strong claims between close methods.
2. **ML did not beat the coverage heuristic:** On clean single-file RTL with exact baseline line-to-test coverage, `changed_region_cov` (`2.50` runs) matched/slightly outperformed `lgbm_ranker` (`2.81` runs). ML ranking would likely add more value on multi-module SoCs with stale/noisy coverage, testbench bugs, and larger commit histories.
3. **Synthetic mutants & zero flakiness:** Mutants are deterministic single/pair line edits (`0` flaky pairs across seeds `42`/`101`) and omit optional PicoRV32 blocks (`ENABLE_IRQ=0`, `ENABLE_MUL=0`, `COMPRESSED_ISA=0`); real historical git fix commits were not inverted.
4. **Templated simulation logs:** Our `cocotb` assertions emit only 6 distinct error templates, limiting text-only clustering separation compared to rich industrial logs.
