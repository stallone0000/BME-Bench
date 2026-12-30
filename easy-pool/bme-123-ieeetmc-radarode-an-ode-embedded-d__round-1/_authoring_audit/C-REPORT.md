# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-123-ieeetmc-radarode-an-ode-embedded-d`

**Verdict**: **APPROVE (`ready_for_luna`)**  
**Audit Score**: **96 / 100**  
**Real Defects**: **0**  
**Theme / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, offline)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Grounding
| Check | Result | Evidence |
|---|---|---|
| Publication year | **PASS** (`2025`) | `seed_spec.json` (`pub_year: 2025`, IEEE TMC; arXiv:2408.01672v2, May 2025) |
| Full-text `paper.pdf` | **PASS** | Valid PDF 1.4, 17 pages, 1.6 MiB (`authoring/.../paper.pdf`) |
| Full-text `paper.txt` | **PASS** | 85,189 characters (`>= 14,000` threshold); contains full radarODE text & equations |
| Official `upstream-repo/` | **PASS** | `git rev-parse HEAD == 7ac6a7f73031aed8ff2b0cb1773563f241e02bc8` (exact match to `seed_spec.json`) |
| `PROVENANCE.md` crosswalk | **PASS** | Maps Sections II.A–V.E, Eqs. (1)–(23), and Algorithm 1 to `MMECG_to_SST.m` and `Projects/radarODE_plus/{nets/ODE_solver.py,utils/ODE/equations.py,utils/ODE/ode_params.py,nets/decoder.py}` |
| Substantive upstream execution | **PASS** | `environment/nets/{ODE_solver.py,equations.py,ode_params.py}` directly vendor the upstream PyTorch PQRST ODE solver (`ode1_solver`, `scale_output`, `d_x_d_t`, `d_y_d_t`, `d_z_d_t`, `ODEParams`) on the critical inference/scoring path (`repair4/equivalence.log`: 81×200 bitwise `max_diff=0.0`; `standalone-bypass == 0.0`) |

---

## 2. Day-1 Anonymity, Provenance Leak & Hygiene Audit
| Check | Result | Details |
|---|---|---|
| Paper/author/venue/URL leaks in agent-visible & task files | **PASS (0 hits)** | Full regex scan across `tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/**` for paper title, `radarODE`, `MMECG`, author names (`Zhang/Guan/Li/Yang/Yue/Lim`), `IEEE`, `TMC`, `arXiv`, `bioRxiv`, `2408.01672`, `DOI`, `zyy0844`, `http://`, `https://`, `github.com`, `gitlab.com` returned **0 matches**. |
| Local usernames, hostnames, internal paths, domestic mirrors | **PASS (0 hits)** | Zero occurrences of `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`. |
| `task.toml` compliance | **PASS** | `author_name = "BME-Bench"`, no `[verifier.environment]` section, `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`. |
| `environment/NOTICE` | **PASS** | Anonymous MIT license notice only; no author/repo identifiers. |

---

## 3. Real-BME-Systems Authenticity Gate
- **Domain authenticity**: Genuine contactless millimeter-wave cardiac displacement inverse problem and ODE-embedded PQRST ECG waveform reconstruction. Requires solving switched 5-bank receiver gain/delay `(G, F)` calibration under corrupted pilot windows, spatial motion covariance suppression and receiver-local transient burst rejection, bounded-increment orientation tracking, delayed mechanical echo separation, cross-epoch mechanical load/filling memory `(L, U)` inversion, and interval-coupled PQRST ODE synthesis via upstream `ode1_solver` + `readout.py`. Not a JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & runtime hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, preserves default root user, sets single-thread BLAS/OMP env vars, runs 100% offline deterministically (`determinism_isolation`: 2/2 exact replay passes with `max_diff <= 1e-9`). Peak oracle RSS is `423,468 KiB` (`413.5 MiB`), well within the `< 3 GiB` limit.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Gate
- **No algorithm leakage**: `environment/CONTRACT.md` specifies the physical forward model, noise/disturbance distributions, factorial regime definitions, ODE readout formulas, and all 78 inclusive thresholds accurately and completely without prescribing any closed-form inversion algorithm.
- **No oracle cheating**: Audited `solution/solve.sh`, `solution/decoder.inc`, and `solution/ODE_solver.inc` line by line. Pure offline NumPy/SciPy signal-processing implementation (joint factor-analysis noise estimation, two-step IRLS switched-bank calibration, HF-residual burst precision weighting, block-wise matched filtering, dynamic-programming beat path selection, forward-backward HMM orientation posterior mean, iterative echo cancellation, mechanical state inversion). Zero `/tests/` reads, zero file I/O, zero hardcoding.
- **Fair headroom (`>= 15%`)**: Across all 78 continuous regime/axis limits in Harbor `oracle`, headroom ranges cleanly from **`+16.61%`** (`Long dense / T`) to **`+24.36%`** (`Recovery / Wave`), with `0` flaky host-load microbenchmarks (`timeout_sec = 600.0` vs `oracle_verify_sec = 133.462 s`, `4.50×` budget margin).
- **Wrong-control discrimination (5/5 fail with `reward = 0.0`)**: Verified directly from Role B's `authoring/.../b-controls/v2/*/results.json`:
  1. `nop`: `reward = 0.0` (`6/246` checks, `0/160` sessions, `0/78` limits)
  2. `standalone-bypass`: `reward = 0.0` (`168/246` checks, `160/160` sessions, `0/78` limits, `min_headroom = -11176.67%`)
  3. `decoupled-static`: `reward = 0.0` (`151/246` checks, `143/160` sessions, `0/78` limits)
  4. `strong-competent-baseline`: `reward = 0.0` (`160/246` checks, `152/160` sessions, `0/78` limits; 8 sessions violate 450 ms separation and median errors fail all 6 axes across regimes)
  5. `r0-winner` (previous Round-0 `gpt-6.2-sol medium` winner): `reward = 0.0` (`169/246` checks, `160/160` sessions, `1/78` limits passed, `77/78` failed, `min_headroom = -425.92%`)

---

## 5. Native Harbor 0.28.0 Receipt Verification (No Redundant Re-Run)
Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-123-ieeetmc-radarode-an-ode-embedded-d-{oracle,nop}`:
- **Timestamp & checksum consistency**: Both trials share `task_checksum = fe9b8bcc5bcbc4951c549cbbcac606f52343e06dbb8c003e3855fa28c0291b62` and completed (`07:46:15` and `07:46:52`) after the latest file modification in `tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/` (`07:40:37`).
- **`oracle` (`bme-123-ieeetmc-radarode-an-ode__Ku43NaQ`)**: `exception_info: null`, `verifier/reward.txt == 1.0`, `verifier/results.json`: `246/246` checks passed (`source_integrity: 6/6`, `determinism_isolation: 2/2`, `session_execution: 160/160`, `regime:*: 78/78`), `elapsed_sec = 133.462`, `max_rss_kib = 423,468`.
- **`nop` (`bme-123-ieeetmc-radarode-an-ode__YKkkcDz`)**: `exception_info: null`, `verifier/reward.txt == 0.0`, `verifier/results.json`: `6/246` passed (`source_integrity: 6/6`, `determinism_isolation: 0/2`, `session_execution: 0/160`, `regime:*: 0/78`), `elapsed_sec = 12.596`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)
1. **All 78 regime/axis limits**: Programmatic AST comparison of `tests/phantom_suite.py:LIMITS` against the 13×6 table in `environment/CONTRACT.md` confirmed **0 mismatches** across all 78 values.
2. **Switched-bank transfer function & pilot coding**: Verified `_active_response` (`0.5 * (K[t-1] - K[t+1])` with zero padding outside `[0, 64]`), switched-bank schedule `(0..4), (0,2), (1,3), (0,4)`, pilot windows `1248:1313` (`1.2*(H[0,0]+H[1,0])`) and `1448:1513` (`1.2*(H[0,0]-H[1,0])`), and half-sample symmetric Gaussian smoothing (`sigma=1.5`, radius 6, `convolve1d(..., mode="reflect")`) match `CONTRACT.md` exactly.
3. **Causal IPC isolation, separation invariant, & metric formulas**: Verified `tests/verify_main.py` stages only authoritative `nets/{__init__,equations,ode_params,readout}.py` (byte-identical to `environment/nets/`) plus candidate `decoder.py` & `ODE_solver.py`, forks a clean per-session child with `/workspace` and `/tests` stripped from `sys.path`, delivers epoch `e+1` only after validating & copying epoch `e`, enforces `min(diff(r_est)) >= 90.0` samples (`450 ms`) across all 47 adjacent pairs including epoch boundaries, and computes all 6 axes (`R`, `RR`, `T`, `Wave`, `Cycle`, top-8 mean `Peak` with multiplicity) exactly as specified in `CONTRACT.md`.

---

## 7. Final Recommendation
All mandatory authenticity, grounding, anonymity, fairness, control-discrimination, and native Harbor 0.28.0 receipt gates pass with zero defects. **Approved as `ready_for_luna` (score 96/100).**
