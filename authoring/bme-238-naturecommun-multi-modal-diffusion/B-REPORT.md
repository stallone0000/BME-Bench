# BME-Bench Role B Blind Independent Verification Report (Round 2)

- **Task ID**: `bme-238-naturecommun-multi-modal-diffusion`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution per `task.toml`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Status**: `ready_for_c`

---

## 1. Strict Blind Pre-Check & Authenticity Audit

1. **Blind Independence**: All verifier code (`tests/reference.py`, `tests/workloads.py`, `tests/run_verifier.py`, `tests/test.sh`) was designed and frozen strictly from public agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) before reading `solution/`. The upstream license (`tests/LICENSE`) was preserved untouched.
2. **Public Digest Integrity**: All 8 public files match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.
3. **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, and `environment/**`.
4. **Container & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and requires zero network access.
5. **Real-BME-Systems Authenticity**: Task builds directly on upstream paired single-cell RNA+ATAC diffusion operators (`backbone.GaussianDiffusion`, `backbone.CrossAttentionBlock_cell`, `backbone.Decoder`), coupling two hard biomedical/computational subproblems:
   - **Pre-path technical calibration (`Profile.calibrate`)**: Blind changepoint detection (`cp in [32, 80]`), gross impulse outlier suppression (`12.5–15.5%` history / `4.5–7.5%` monitor, SD `0.43`), hidden-rank orthogonal shared (`2–4`) vs private (`1–2` per assay) subspace recovery (`5–7` total modes), and asymmetric-noise replicate fusion (`sd in [0.016, 0.029]`) committed irrevocably before trajectories exist.
   - **Coupled bidirectional sparse cross-attention planning & exact sensitivity execution (`Profile.plan` + `Cell.sparse`)**: Single shared positive support of cardinality `N * degree = 192` (`min_inc >= 4`) preserving closed-loop nonlinear feedback trajectories (`1.15 * tanh`), exact local diagonal Jacobians (`DR, DA`), conditional contrasts (`F_A - J`, `F_R - J`), and downstream decoded scRNA-seq (Hellinger) + scATAC-seq (Brier) assay profiles.
6. **Contract Consistency**: No ambiguity, contradiction, or unfair hidden trap found in `environment/CONTRACT.md`.

---

## 2. Independent Hidden Verifier Design (`tasks/bme-238-naturecommun-multi-modal-diffusion/tests/`)

| File | Role |
|---|---|
| `tests/test.sh` | Harbor 0.28.0 main-container entrypoint (`trap cleanup EXIT`, single-thread env caps, guaranteed JSON + reward output) |
| `tests/reference.py` | Independent exact math reference (`GaussianDiffusion`, `CrossAttentionBlock_cell._forward`, `ref_sparse_step`, central finite-difference Jacobians, `W` feasibility invariants, closed-loop 3-lane replay, 6 fidelity metrics + `Decoder` validation) |
| `tests/workloads.py` | Independent deterministic generator for 6 instrument regimes × 2 biological panels × 80 cells (`960` cells total) with tied scRNA negative-binomial counts & scATAC binary peak embeddings, random Haar orthogonal drift modes, changepoints, gross outliers, and live 64-dim block projections |
| `tests/run_verifier.py` | 2-worker `spawn` multiprocess harness (`torch.no_grad()`, 1 Torch thread per worker) enforcing interface, anti-bypass, determinism, memory (`parent + 2 * max_worker < 2048 MiB`), no extra processes/GPU, and all 12 continuous SLAs |
| `tests/LICENSE` | Preserved upstream MIT license |

### Verification Families (10 Families, 39 Mandatory Checks)

1. **`integrity_and_boundary` (5 checks)**: `backbone.py` SHA-256 byte-identity (`badf85bb...`), module imports, strict subclassing (`Profile(GaussianDiffusion)`, `Cell(CrossAttentionBlock_cell)`), inherited operator equivalence (`q_sample`, `_forward` `<= 1e-13`), and `Profile.path` preservation across `N in {8, 12, 24}`, `T in {2..5}`, endpoints `0` and `999`, random/constant/zero vectors (`<= 1e-12`).
2. **`planning_and_execution_probes` (14 checks)**:
   - 9 isolated centered planning probes WITHOUT prior `calibrate`: `(2,8,3)` (`min_inc=1`), `(3,12,5)` (`min_inc=4`), `(5,24,8)` (`min_inc=4`), covering standard, exact ties, near-zero variance, varied signs/magnitudes, no input/parameter mutation, and sparse execution accuracy `<= 1e-8`.
   - Live-parameter & multi-batch execution probes (`B in {1, 2, 3, 5}`) using an independently supplied asymmetric feasible `W` (`N=12, degree=4`) across all 4 sign combinations on mutated live block weights (`<= 1e-8`), central finite-difference diagonals (`h=1e-6`, `<= 1e-7`), batch permutation & single-row consistency (`<= 1e-12`), calibration contract & cell isolation, and exact bit-for-bit reproducibility across fresh instances and both concurrent worker processes.
3. **`resource_and_discipline` (2 checks)**: Combined peak RSS (`parent + 2 * max_worker < 2048 MiB`), zero spawned child processes, zero GPU initialization.
4. **6 Independent Instrument Regimes (`R1`–`R6`, 6 checks, 160 cells / 2 panels each)**:
   - `R1_balanced`: balanced readout SD `(0.017–0.021)`, balanced modes `(3,1,2)` & `(3,2,1)`.
   - `R2_asymmetric_rna_noisy`: noisy RNA `(0.024–0.029)` vs precise ATAC `(0.016–0.019)`.
   - `R3_asymmetric_atac_noisy`: precise RNA `(0.016–0.019)` vs noisy ATAC `(0.024–0.029)`.
   - `R4_shared_heavy`: 4 shared modes `(4,1,1)` & `(4,2,1)`, high coupling `(0.30–0.40)`.
   - `R5_private_heavy`: 4 private modes `(2,2,2)`, asymmetric coupling including `0.15` endpoint.
   - `R6_simultaneous_stress`: high noise `(0.023–0.029)`, high gross outlier rate `(6.2–7.5% / 14.2–15.5%)`, late changepoint `(56–80)`, 7 total modes `(4,1,2)` & `(3,2,2)`, coupling hitting `0.45` endpoint.
5. **`fidelity_ceilings` (12 checks)**: Exact pooled mean and worst-regime ceilings across all 6 measures (`shared_drift`, `private_drift`, `response`, `sensitivity`, `conditional_contrast`, `assay_error`) without rounding.

---

## 3. Wrong-Control Discrimination Matrix (8 Independent Controls)

All controls were stored privately in `authoring/bme-238-naturecommun-multi-modal-diffusion/b-controls/r2_controls/` and evaluated inside a clean container against the frozen `tests/` suite. Every wrong control scored **`0.0`**:

| Control | Description | Pass / Total | Reward | Shared (Pool/Worst) | Private (Pool/Worst) | Response (Pool/Worst) | Sensitivity (Pool/Worst) | Contrast (Pool/Worst) | Assay (Pool/Worst) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`sparse` raises `NotImplementedError`) | 8 / 37 | **0.0** | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Drops `backbone` inheritance; ignores `W` in `sparse` | 4 / 25 | **0.0** | — | — | — | — | — | — |
| `ctrl3_decoupled_naive` | Exact `sparse`, 50/50 split of monitor mean, circular uniform `W` | 21 / 39 | **0.0** | 0.0967 / 0.1018 | 0.0967 / 0.1028 | 1.0247 / 1.1717 | 0.6863 / 0.7377 | 1.1560 / 1.3336 | 0.2714 / 0.3057 |
| `ctrl4_strong_competent` | Bug-free strong classical baseline (CP cov scan + RPCA trim + cross-cov SVD + orth PCA + Huber IRLS + greedy swap support + NNLS) | 21 / 39 | **0.0** | 0.0480 / 0.0590 | 0.0566 / 0.0686 | 0.7686 / 0.8985 | 1.2951 / 1.4483 | 0.7286 / 0.8513 | 0.1873 / 0.2151 |
| `ctrl5_r1_winner_no_cal` | Classical replay planner with zero calibration | 20 / 39 | **0.0** | 0.1186 / 0.1442 | 0.1230 / 0.1410 | 1.0031 / 1.1161 | 1.4859 / 1.6098 | 0.6779 / 0.8492 | 0.2181 / 0.2460 |
| `ctrl6_r1_oracle_no_cal` | **Exact Round 1 winning strategy**: full oracle C++ planner + exact `sparse`, zero calibration | 21 / 39 | **0.0** | 0.1186 / 0.1442 | 0.1230 / 0.1410 | 0.1892 / 0.2180 | 0.0709 / 0.0831 | 0.1555 / 0.1974 | 0.0515 / 0.0586 |
| `ctrl7_oracle_plan_ctrl4_cal` | Half-oracle ablation: oracle C++ planner + `ctrl4` classical calibration | 23 / 39 | **0.0** | 0.0480 / 0.0590 | 0.0566 / 0.0686 | 0.0429 / 0.0598 | 0.0333 / 0.0366 | 0.0372 / 0.0557 | 0.0115 / 0.0150 |
| `ctrl8_oracle_cal_ctrl4_plan` | Half-oracle ablation: oracle calibration + `ctrl4` classical planner | 25 / 39 | **0.0** | 0.0041 / 0.0053 | 0.0042 / 0.0056 | 0.7683 / 0.8922 | 1.2924 / 1.4484 | 0.7348 / 0.8588 | 0.1863 / 0.2130 |
| **CONTRACT Ceilings** | — | 39 / 39 | **1.0** | **0.00486 / 0.00655** | **0.00542 / 0.00740** | **0.01260 / 0.01460** | **0.03760 / 0.04250** | **0.01645 / 0.01850** | **0.00338 / 0.00395** |

Notice that **both** subproblems independently gate `1.0`: `ctrl6` proves the exact Round 1 winning strategy fails all 6 fidelity axes (`0.0`); `ctrl7` proves even with an oracle planner, strong classical calibration fails 5/6 axes (`0.0`); `ctrl8` proves even with oracle calibration, a strong classical planner fails 4/6 axes (`0.0`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward.txt = 1.0`, `39/39` checks passed, **`0` exceptions**, verifier runtime **`70.695s`** (`8.49x` below `600.0s` timeout, total Harbor trial `90s`), peak memory **`1625.76 MiB < 2048.0 MiB`** (`parent=540.97 MiB`, `max_worker=542.39 MiB`), `max_sparse_exec_err = 3.55e-15`.
- **Harbor `nop`**: `reward.txt = 0.0`, `8/37` checks passed, **`0` exceptions**, verifier runtime **`1.49s`** (total Harbor trial `16s`).

### Oracle Fidelity & Headroom Table

| Measure | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Worst Regime | Worst Ceiling | Worst Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| `shared_drift` | `0.004064` | `0.00486` | **+16.4%** | `0.005254` | `R6_simultaneous_stress` | `0.00655` | **+19.8%** |
| `private_drift` | `0.004163` | `0.00542` | **+23.2%** | `0.005571` | `R6_simultaneous_stress` | `0.00740` | **+24.7%** |
| `response` | `0.010012` | `0.01260` | **+20.5%** | `0.011080` | `R3_asymmetric_atac_noisy` | `0.01460` | **+24.1%** |
| `sensitivity` | `0.028545` | `0.03760` | **+24.1%** | `0.031450` | `R4_shared_heavy` | `0.04250` | **+26.0%** |
| `conditional_contrast` | `0.013546` | `0.01645` | **+17.7%** | `0.015553` | `R3_asymmetric_atac_noisy` | `0.01850` | **+15.9%** |
| `assay_error` | `0.002493` | `0.00338` | **+26.2%** | `0.002714` | `R3_asymmetric_atac_noisy` | `0.00395` | **+31.3%** |

All 12 continuous SLAs achieve `>= 15.9%` fair oracle headroom (`15.9%–26.0%` on the binding axes), with clean post-verification Docker cleanup (`bmebench-b-bme-238-naturecommun-multi-modal-diffusion:verify` removed, zero orphaned containers).
