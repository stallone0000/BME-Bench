# Role C Final Gate Adjudication Report — `bme-215-neurips-csbrain-a-cross-scale-spat`

- **Task ID**: `bme-215-neurips-csbrain-a-cross-scale-spat`
- **Subdomain / Stack**: `T07_NRE` / `neuro-signal` (`gpus = 0`, CPU-only offline PyTorch)
- **Round**: `1`
- **Final Status**: `finalized`
- **Difficulty Label**: `sol62-medium-unsolved-0of1`
- **Audit Score**: `96 / 100`
- **Verified (UTC)**: `2026-12-31T08:20:56Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`, 0/1)

Inspected trial directory:
`/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-215-neurips-csbrain--r1-a1-1798704418/bme-215-neurips-csbrain-a-cross__qezKfgp`

### Execution Validity
- **Clean native Harbor run**: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`, `valid_execution = true`, matching `task_checksum = d89c0d4ff7af804d2927f4a3af8a3813b24c587852ee4da0842481c620887431` with Oracle R1 (`1.0`, `58/58` checks, `254.2 s`, `673.77 MiB` RSS) and NOP R1 (`0.0`).
- **Zero infrastructure/proxy/Docker errors**: `trial.log` contains zero errors; `agent/codex.txt` shows 66 turns, 46 shell commands, 8,034 reasoning output tokens, `747.83 s` total elapsed (`~501 s` agent execution, `223.94 s` verifier runtime, `795.75 MiB` peak RSS vs. `3072 MiB` budget).
- **Substantive genuine solver attempt**: The solver read `CONTRACT.md`, `recorder.py`, `smoke.py`, and `Dockerfile`, repaired all four firmware bugs, implemented an 18 KB `recovery.py` (spectral/spatial GP conditioning, boundary-transition pointer estimator, L-BFGS nonlinear telemetry optimization with IRLS outlier rejection, and bounded CAR feasibility projection), profiled CPU runtime, and verified `smoke.py` plus custom synthetic tests.

### Root Cause of Failure (Genuine Algorithmic Difficulty, Zero Task/Grader Bugs)
- **Checks passed (`47 / 50`)**:
  - `calibration_and_structure`: `6/6` pass
  - `firmware_conformance`: `12/12` pass (`out_rel_err <= 7.9e-7`, `grad_rel_err <= 1.01e-6`, exact zero masked gradients)
  - `hard_invariants_and_edges`: `4/4` pass (both `N=2, K=4/40` edges, exact repeatability `rel_err = 0.0`, RSS `795.75 <= 3072 MiB`)
  - Full regimes passed (`3/5`): **Staggered spindles** (26–40% headroom), **Migrating multiband** (27–60% headroom), **Chain surge** (8–51% headroom).
- **Checks failed (`3 / 50`)**:
  - **Posterior alpha** (`early_stop_limit_exceeded: Z: 0.0410 > 0.0249` after 3/10 cases): Case `01` succeeded (`W=0.087, V=0.009, Z=0.011`), while cases `00` and `02` suffered severe encoder-feature mismatch (`Z=0.197` and `0.201`, `W=0.360` and `0.367`).
  - **Bilateral burst** (`early_stop_limit_exceeded: Z: 0.0501 > 0.0460` after 4/5 cases): `Z = 0.066, 0.082, 0.042, 0.060` (and elevated `V = 0.033, 0.032`).
  - **Pooled SLA**: Failed (`only 3/5 regimes completed`).
- **Mechanism**: In `recovery.py`, `_local_states(...)` fixed the circular-buffer bank pointer path `(d_even, d_odd)` solely from the raw trace stream (tapered local spectral NLL + cross-patch boundary covariance) without using the nonlinear neural encoder backup `packet` to disambiguate global/common-mode circular shifts or ambiguous transitions. Under quasi-periodic narrowband alpha waves (`Posterior alpha`) and high-noise, high-refresh, bursty multi-lead dropouts with heavy packet impulses (`Bilateral burst`), raw-only pointer estimation locked onto wrong shifts prior to L-BFGS, causing large irreversible `Z` (and `V/W`) errors. By contrast, the verified Oracle uses nonlinear encoder timing disambiguation and joint Schur-complement `(h, source)` conditioning to pass `58/58` checks with `18.01%–62.71%` headroom across all 36 metric cells.

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Verification

All mandatory provenance and cleanliness checks passed directly on disk:
1. **`paper.txt`**: Present (`154,666` chars / `155,994` bytes, `>= 14,000` chars).
2. **`paper.pdf`**: Present (`15,485,769` bytes, valid `%PDF-1.5`, NeurIPS 2025 46-page proceedings).
3. **`upstream-repo/`**: Present, `origin = https://github.com/yuchen2199/csbrain`, `HEAD = 185aee55b24d0410a830df8dd08d03f675616998`.
4. **`PROVENANCE.md`**: Present (`5,539` bytes), documents exact NeurIPS 2025 venue and complete Paper Sections/Equations ↔ Upstream Repo Files mapping.
5. **Zero leaks in `tasks/bme-215-neurips-csbrain-a-cross-scale-spat/`**: Recursive scan across all 13 files confirmed **0 symlinks**, **0 provenance leaks** (title, acronym, authors, venue, URLs, DOIs, commit SHAs, upstream dataset names), and **0 anonymity/host/mirror leaks** (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirror URLs).

---

## 3. Verdict

Task **`bme-215-neurips-csbrain-a-cross-scale-spat`** is **finalized** as **`sol62-medium-unsolved-0of1`** with `C-FINAL-DGX.json` written and verified.
