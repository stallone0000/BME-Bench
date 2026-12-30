# Role C Final Gate Adjudication Report — `bme-201-iclr-cbramod-a-criss-cross-brain-f`

- **Task ID**: `bme-201-iclr-cbramod-a-criss-cross-brain-f` (`T07_NRE`, `neuro-signal`, CPU-only `gpus = 0`)
- **Final Status**: `finalized`
- **Difficulty Label**: `sol62-medium-unsolved-0of1` (`round = 1`, `gate_mode = sol62_medium_x1`)
- **Audit Score**: `97 / 100`
- **Task Checksum (Oracle / NOP / Sol62M exact match)**: `1a4b5996cabc5b6e17098f3cb7a32001e4ed8f6ae9a359e2c287827d2fe02c69`

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Trial Adjudication

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-201-iclr-cbramod-a-c-r1-a1-1798623864/bme-201-iclr-cbramod-a-criss-cro__6DZe7DX`
- **Execution Validity**: **PASS (Clean, Valid Execution)**
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`, total runtime `585.8 s`, `21,134` output tokens (`6,883` reasoning tokens), `21` shell commands (`42` exec events / `60` turns).
  - `agent/codex.txt` confirms zero Harbor, Docker, or proxy errors. The solver inspected `CONTRACT.md`, `stripes.py`, `instrument.py`, `bench.py`, and `smoke.py`, implemented `TransformerEncoder.pullback`, `ArrayModel.transfer`, `ArrayModel.recover`, and a custom `replay.py` module, wrote local calibration and synthetic replay tests, passed `smoke.py`, and terminated cleanly.
- **Verifier Breakdown (`verifier/results.json`, `52 / 92` passed, `51.04 s`, `1307.37 MiB` RSS)**:
  - **Passed**: `integrity_and_anti_bypass` (`5/5`), `calibration_standalone_and_edge` (`4/4`, `rel_cot = 0.0`, `rel_resp = 0.0`), `determinism_full_session_replay` (`0.00e+00`), `peak_rss_budget`, `runtime_guard_budget`, all 3 Hard Checks across all 50 triggers, and all 10 survey (`e = 0`) triggers (`ratios 0.97–1.01`).
  - **Failed (`40/92`)**: Failed `global_mean_nuisance_separation` (`1.25414 > 1.22`) and per-regime maxes (`> 1.255`) in **all 5 regimes**:
    - `synchronous_drives`: `1.25755–1.31355` (all 5 readouts > `1.255`)
    - `contact_dropout`: `nuisance_separation = 1.27282`
    - `ocular_memory`: up to `1.30656` (3 readouts > `1.255`)
    - `crowded_fast_transients`: up to `1.34505` (2 readouts > `1.255`)
    - `correlated_line_interference`: `1.61448–1.81606` (all 5 readouts > `1.255`; 8/10 triggers failed)
- **Root-Cause Verification (Genuine Solver Defect, Zero Task/Grader Bugs)**:
  - Forensic review of the solver's `replay.py` in `agent/codex.txt` traced the failure directly to `Measurement.whiten()`: the solver computed the lower-triangular Cholesky factor `chol = linalg.cholesky(cov[good, good], lower=True)`, then invoked `_triangular(chol, ...)` where `_triangular(a, b, lower=False)` defaults to `lower=False`. Consequently, `scipy.linalg.solve_triangular` read only the upper triangle (`diag(L)`), silently omitting off-diagonal GLS whitening in the joint prefix Gauss–Newton estimator (`_prefix`). In addition, the solver never validated its synthetic tests against the prefix Fisher/CRLB normalization under ill-conditioned correlated line covariance (`cond(Σ_e) <= 241`).
  - `CONTRACT.md` unambiguously specifies `Σ_e` (`cond <= 241`), inverse lower-Cholesky whitening `Σ_j[I_j, I_j]`, and the exact prefix CRLB ratios and limits. Both the R1 Harbor oracle (`bme-pf-bme-201-iclr-cbramod-a-criss-c-ora-r1`, `92/92`, `reward = 1.0`, `17.88%–19.05%` headroom) and Role B's independent blind solver (`92/92`, `reward = 1.0`) pass cleanly, while R1 Harbor NOP fails (`bme-pf-bme-201-iclr-cbramod-a-criss-c-nop-r1`, `reward = 0.0`).
  - **Adjudication**: Valid `0/1` failure due to genuine numerical/statistical engineering complexity -> **`sol62-medium-unsolved-0of1`**.

---

## 2. Absolute Final Gate — Paper Grounding, Official Repo & Day-1 Anonymity

- **2025 Full-Text Paper**:
  - `paper.pdf`: Present (`2,255,209` bytes, valid PDF 1.7), *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding* (ICLR 2025, `arXiv:2412.07236v6`).
  - `paper.txt`: Present, **138,221 chars** (`>= 14,000` char requirement).
- **Official Upstream Repo**:
  - `upstream-repo/`: Present on disk at exact verified commit `b9e961003214326972c567eff390e75b0287e32a` (`models/cbramod.py`, `models/criss_cross_transformer.py`, etc.).
- **Provenance Record**:
  - `PROVENANCE.md`: Present with exact ICLR 2025 venue and complete Paper Sections/Equations ↔ Upstream Repo Files mapping table.
- **Zero Provenance & Anonymity Leaks (`tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f/`)**:
  - Full-tree `grep` across `tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f/` confirmed **0** anonymity/infrastructure leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirror URLs) and **0** provenance leaks (paper title, authors, venue, DOI, URLs, dataset names) in any agent-visible file (`instruction.md`, `task.toml`, `environment/**`, `solution/**`). The unmodified upstream MIT notice is preserved solely outside the agent workspace in `tests/NOTICE` for license compliance.

---

## 3. Decision

Task `bme-201-iclr-cbramod-a-criss-cross-brain-f` passes all Role C Final Gate checks and is **finalized** as **`sol62-medium-unsolved-0of1`**.
