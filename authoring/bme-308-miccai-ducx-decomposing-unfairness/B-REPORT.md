# Role B Independent Verifier Report — `bme-308-miccai-ducx-decomposing-unfairness`

## 1. Blind Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 digests of all 8 public files against `PUBLIC-HANDOFF.md` (100% match). Content grep across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames/hostnames/internal paths/mirror URLs.
- **Container & Harbor Hygiene**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch env vars, and `tests/` contains no `tests/Dockerfile` (Harbor 0.28.0 main-container verifier architecture).
- **Real-BME-Systems Authenticity**: Grounded directly in the upstream chest-imaging tool-agent fairness auditing pipeline (`fairness_posthoc.py` and `trajectory.py`, with exact clinical tool aliases, `<think>` private-reasoning stripping, hedging/demographic lexical cues, and subgroup outcome/exposure/routing/language disparity definitions). `CONTRACT.md` is complete, unambiguous, and mathematically sound.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Files under `tasks/bme-308-miccai-ducx-decomposing-unfairness/tests/`:
- `test.sh` (`chmod +x`): Harbor entrypoint with `trap cleanup EXIT`, 2-thread caps, crash/timeout-safe fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `site_generator.py`: Deterministic, offline synthetic generator for **12 hidden clinical sites** (`60` pilot batches + `640` target batches × `N=10` studies per site), synthesizing realistic 20×20 frontal chest projections (chest wall, spine, bilateral aerated lungs, diaphragm, cardiac silhouette, dependent pleural fluid, focal opacity, rib markings), additive spatially correlated background + structured harmonic/parity/quadrant banding + non-stationary per-batch and per-acquisition noise across the four readout quadrants meeting between indices 9 and 10, balanced 5/5 group attributes, randomized 6-choice answers with reliability/group/tool effects, and multi-turn traces extracted directly via `/workspace/trajectory.question_features`.
- `worker_site.py`: Fresh isolated Python 3 subprocess per site enforcing `/workspace/fairness_posthoc.py` import path, SHA-256 input-array immutability, and `/proc/self/status` `VmHWM` peak memory tracking.
- `run_verifier.py`: Orchestrates **24 mandatory hidden checks across 8 families**.

### Hidden Verification Families (8 Families, 24 Cases)
1. **`R1_banding`** (Sites 0–1): Heavy spatially correlated scatter background + strong harmonic/parity readout banding + quadrant DC steps; reversed demographic polarity across sites.
2. **`R2_quad_drift`** (Sites 2–3): Strong asymmetric non-stationary noise drift and per-acquisition exposure variation across the four readout quadrants.
3. **`R3_low_snr_coupled`** (Sites 4–5): Severe image degradation requiring multi-modal fusion with answer reliability, tool routing, and lexical cues.
4. **`R4_rel_drift_rare`** (Sites 6–7): Non-stationary answer reliability drift coupled with rare-tool (`VIS`, `GRD`) subgroup exposure and routing disparities.
5. **`R5_reversed_confound`** (Sites 8–9): Opposite-sign subgroup fairness disparities with demographic-anatomy confounding.
6. **`R6_compound`** (Sites 10–11): Compound stress combining banding, quadrant steps, quadrant noise drift, reliability drift, and rare-tool disparities.
7. **`invariants_and_contract`** (4 cases): `trajectory.py` byte-for-byte SHA-256 check (`1137563f...`), functional trace extraction check (`<think>` stripping, aliases, nested content), edge-case `run_single` check (zero-support rare tools -> `0.0`, zero-support routing rows -> `0.0`, fractional `P`, non-5/5 split), and fresh-process determinism replay on Site 0 (`max_diff <= 1e-10`).
8. **`sla_and_resources`** (8 cases): All 6 pooled + worst-site binary scoring ceilings from `CONTRACT.md`, peak RSS `< 3072 MiB`, and total verification runtime `< 580s`.

## 3. Discrimination Matrix (5 Independent Wrong Controls vs Native Harbor Oracle)
All controls are stored privately in `authoring/bme-308-miccai-ducx-decomposing-unfairness/b-controls/` and were executed through `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread env vars):

| Candidate | Reward | Cases Passed | Invariants | Failed Families | Failed SLA Metrics (of 6) | Runtime (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **24 / 24** | **4 / 4** | None (0) | **0 / 6** | **46.57** | **192.8** |
| Ctrl 1: **Harbor `nop`** (untouched starter) | 0.0 | 3 / 24 | 2 / 4 | All 8 families | 6 / 6 (uncomputed) | 21.15 | 72.7 |
| Ctrl 2: `ctrl2_bypass` (uniform doubly stochastic `P`, exact `run_single`) | 0.0 | 7 / 24 | 4 / 4 | 7 families (`R1`–`R6`, `sla`) | 5 / 6 (`missing`, `out`, `exp`, `rt`, `lang`) | 19.19 | 83.2 |
| Ctrl 3: `ctrl3_naive_l2_hungarian` (isotropic L2 + Hungarian, exact `run_single`) | 0.0 | 6 / 24 | 4 / 4 | 7 families (`R1`–`R6`, `sla`) | 6 / 6 (all) | 25.76 | 153.7 |
| Ctrl 4: `ctrl4_strong_static_exact_perm` (bug-free pilot shrunk covariance + answer + group/edges/words NB + exact permanent) | 0.0 | 14 / 24 | 4 / 4 | 4 families (`R1`, `R2`, `R6`, `sla`) | 6 / 6 (all 12 ceilings failed) | 21.02 | 133.6 |
| Ctrl 5: `ctrl6_strong_static_em_exact_perm` (bug-free 6400-study target EM covariance + answer + NB + exact permanent, no per-acquisition/quadrant tracking) | 0.0 | 15 / 24 | 4 / 4 | 4 families (`R1`, `R2`, `R6`, `sla`) | 5 / 6 (`missing`, `spurious`, `out`, `exp`, `lang`) | 74.95 | 153.7 |

*(Additional Sinkhorn variants `ctrl4_strong_static_sinkhorn` and `ctrl5_strong_static_em_sinkhorn` also scored `0.0`.)*

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table
- **Harbor `oracle` job**: `bme-308-miccai-ducx-decomposing-unfairness-oracle` — **Reward `1.0`**, **0 exceptions**, verifier runtime **`46.57s`** (`verifier.timeout_sec = 600.0s` = **`12.9×`** oracle verify time, exceeding `>= 4×`), peak RSS **`192.8 MiB`** (`< 3072 MiB`).
- **Harbor `nop` job**: `bme-308-miccai-ducx-decomposing-unfairness-nop` — **Reward `0.0`**, **0 exceptions**, verifier runtime **`21.15s`**.

| Metric | Harbor Oracle Pooled | Pooled Ceiling | Oracle Pooled Headroom | Harbor Oracle Worst | Worst Ceiling | Oracle Worst Headroom | Ctrl 4 (Static + Exact Perm) Pooled / Worst | Ctrl 5 (Static-EM + Exact Perm) Pooled / Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Missing true weight RMS | 0.3179 | 0.4100 | **+22.5%** | 0.3579 | 0.4720 | **+24.2%** | 0.4402 / 0.5285 (**FAIL**) | 0.4190 / 0.4820 (**FAIL**) |
| Spurious weight vector RMS norm | 0.2477 | 0.3300 | **+24.9%** | 0.2724 | 0.3650 | **+25.4%** | 0.3363 / 0.3766 (**FAIL**) | 0.3307 / 0.3690 (**FAIL**) |
| Outcome error | 0.0253 | 0.0377 | **+32.8%** | 0.0313 | 0.0436 | **+28.3%** | 0.0403 / 0.0546 (**FAIL**) | 0.0380 / 0.0488 (**FAIL**) |
| Exposure error | 0.0492 | 0.0675 | **+27.1%** | 0.0594 | 0.0785 | **+24.4%** | 0.0794 / 0.1039 (**FAIL**) | 0.0744 / 0.0923 (**FAIL**) |
| Routing error | 0.0265 | 0.0430 | **+38.4%** | 0.0344 | 0.0540 | **+36.2%** | 0.0433 / 0.0602 (**FAIL**) | 0.0399 / 0.0531 (PASS) |
| Language error | 0.0253 | 0.0340 | **+25.5%** | 0.0312 | 0.0417 | **+25.2%** | 0.0397 / 0.0527 (**FAIL**) | 0.0367 / 0.0466 (**FAIL**) |

## 5. Blind Independence Note & Calibration Finding
During blind construction (before reading `solution/`), an initial generator prototype modeled banding with 115 independent per-row/per-column/half-row/half-column nuisance degrees of freedom out of 400 pixels. While an EM covariance-whitening solver passed that prototype, native Harbor `oracle` failed `R1_banding`/`R4`/`R5` because 115 nuisance modes exceeded physically realistic low-rank flat-panel detector banding and polluted the bottom-360 eigenvalue floor in a 400-pixel detector. Replacing the 115-DOF unphysical banding with physically structured low-rank scatter + harmonic/scanline-parity banding + readout quadrant DC steps (rank ~26) plus per-batch and per-acquisition quadrant heteroscedasticity restored full physical realism: Harbor `oracle` passed `24/24` (`reward=1.0`) with **22.5%–38.4%** headroom on every ceiling while **all 5 independent wrong controls**—including bug-free multi-modal static-EM + exact-permanent baselines—failed `0.0` across 4–8 families and 5–6 SLA metrics.

## 6. Conclusion
All Role B acceptance criteria are satisfied. Status: **`ready_for_c`**.
