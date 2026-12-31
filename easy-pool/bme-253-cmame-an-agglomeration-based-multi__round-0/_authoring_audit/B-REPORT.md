# Role B Independent Blind Grader Report — `bme-253-cmame-an-agglomeration-based-multi`

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, and froze the hidden verifier (`tests/test.sh` and `tests/grade.py`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before ever inspecting `solution/`.
- **Day-1 Anonymity & Provenance**: Verified zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Collective Apache-2.0 / LGPL-2.1 license terms preserved.
- **Dockerfile & Base Image**: Uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread BLAS/OMP env vars, compiles `/opt/sheet.so` from `native.cc`, and stores immutable harness copies in `/opt/fixed/`.
- **Real-BME-Systems Authenticity**: Authentic computational cardiac electrophysiology + agglomeration multigrid PDE inverse problem grounded in upstream C++ Boost.Geometry R-tree agglomeration (`poly_utils.h`), 2D Aliev-Panfilov/Rogers-McCulloch DG ionic kernel (`native.cc`), and consistent SIPG mass/stiffness operators (`sheet.py`).
- **Contract Clarity**: `CONTRACT.md` specifies exact units, Q1 corner registration, transfer exactness (`<= 1e-10`), two-level multigrid replay (`P^T A P` coarse solve + symmetric polynomial smoother, `<= 30` iters to `1e-8`, phantom stability bounds `[-0.2, 1.25]`), all 5 loss definitions, and exact pooled & per-regime binary limits with zero ambiguity or undocumented tie-breaks.

## 2. Independent Hidden Verifier Design (`tests/test.sh`, `tests/grade.py`)
- **Isolated Clean Evaluation**: Copies ONLY submitted `/workspace/poly_utils.h` and `/workspace/estimate.py` into a fresh temporary working directory alongside immutable `/opt/fixed/{sheet.py,transfer.cc,batch.py}`; cleans up on `EXIT`; fully offline (`allow_internet = false`); 2-thread deterministic execution.
- **8 Hidden Verification Families (`39` Total Mandatory Checks)**:
  1. **`F1_build_and_transfer_exactness` (5 cases)**: `g++ -std=c++17 -O2` build of `transfer.cc`; anti-bypass verification that `sheet::partition(n)` matches `/opt/sheet.so`'s upstream Boost.Geometry R-tree grouping for `n=8,16`; exact Q1 polynomial reproduction (`1, X, Y, XY`, error `<= 1e-10`) and weight bounds `[0,1]` across `n=8, 12, 16`.
  2. **`F2_multigrid_preconditioner_convergence` (12 cases)**: Builds sparse prolongation `P` from submitted `out/blocks` (`n=16`), verifies `P^T A P` symmetry/SPDness, and executes full 7-step nonlinear cardiac replay on all 12 hidden regimes (`B=128` each) using a two-level preconditioner (`P^T A P` direct Cholesky coarse solve + symmetric degree-3 Chebyshev polynomial smoother) with PCG starting from prior voltage (`rel_res <= 1e-8` within `<= 30` iters per step) and phantom cell-mean stability in `[-0.2, 1.25]`.
  3. **`F3_interface_determinism_and_resources` (5 cases)**: Single-interpreter batch execution with shape/dtype/finiteness/`[0, 0.8]` checks and targeted audit hook blocking forbidden `/tests`/`/logs` reads, subprocess spawns, and network sockets (without restricting `/proc` or standard numerical runtimes); Peak RSS `<= 3072 MiB`; zero persistent stray files; boundary/malformed stress batch (blank input, full frame-0 border occlusion, valid out-of-range noisy values `-0.18`/`+1.32`, 35% random missingness); exact 2-thread determinism (`max_abs_diff <= 1e-12`).
  4. **`F4_nominal_and_optical_degradation` (3 regimes, `B=128` each)**: `R01_nominal_isotropic`, `R02_high_optical_blur` (`blur=0.98`), `R03_heavy_read_noise` (`noise=0.0118`).
  5. **`F5_anisotropic_and_extreme_diffusion` (3 regimes, `B=128` each)**: `R04_aniso_fast_x` (`rx=0.76, ry=0.08`), `R05_aniso_fast_y` (`rx=0.07, ry=0.72`), `R06_high_diffusion_fast_dt` (`dt=0.00025, rx=0.74, ry=0.62`).
  6. **`F6_outliers_tilt_and_occlusion` (3 regimes, `B=128` each)**: `R07_severe_transient_spikes` (`6%` spikes up to `±0.35` + strong tilt), `R08_persistent_and_border_occlusion` (two `2x2` persistent blocks + `2.5%` persistent dead pixels + `14%` border occlusion), `R09_strong_tilt_and_dropouts` (`±0.058` tilt + `12%` random dropouts).
  7. **`F7_pathology_and_multi_site_geometry` (3 regimes, `B=128` each)**: `R10_dense_6sites_overlap` (`sites=6`), `R11_narrow_spots_low_diffusion` (`dt=0.00014, rx=0.06, ry=0.09, sites=3`), `R12_strong_residual_refractory_stress` (strong coupled Phase-3 repolarizing tail `u_0/w_0` + `2x3` persistent occlusion + combined optical stress).
  8. **`F8_pooled_and_global_sla` (5 cases)**: Unweighted pooled arithmetic means across all 12 regimes for `Core`, `Spill`, `Edge`, `Late`, `Charge`.

- **Initial Blind Calibration Finding**: On the initial blind draft of `grade.py`, the oracle passed 38/39 checks (all 5 pooled metrics and 11/12 regimes) and failed only `R06` on `Late`, which exposed two biophysical defects in the draft generator: (a) sampling residual `u_0` and refractoriness `w_0` independently caused unpaced tissue (`u_0 > a = 0.013` with low `w_0`) to spontaneously auto-depolarize rather than repolarize, and (b) adding an unnormalized shifted lobe on top of `s = 1.85` spots pushed total spot width past `CONTRACT.md`'s `1.95` bound. Coupling Phase-3 repolarizing `(u_0, w_0)` and peak-normalizing unimodal asymmetric shoulders resolved both generator issues while tightening `Core/Spill/Edge/Charge` degradations into a balanced headroom profile.

## 3. Discrimination Control Matrix (Private `b-controls/`)

All 5 independent wrong controls were executed inside the verification image (`--cpus=2`, 2-thread BLAS/OMP) against the exact frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | F1 (Transfer) | F2 (MG Replay) | F3 (Interface) | F4–F7 (Regimes) | F8 (Pooled Core / Spill / Edge / Late / Charge) |
|---|---|---:|---:|:---:|:---:|:---:|:---:|---|
| `c1_nop` | Untouched starter workspace | **0.0** | 3/39 | FAIL (2/5) | FAIL (0/12) | FAIL (1/5) | FAIL (0/12) | Incomplete |
| `c2_standalone_bypass` | Tampers `partition(n)` (bypasses Boost R-tree) + standalone blur-only estimator | **0.0** | 6/39 | FAIL (1/5) | FAIL (0/12) | PASS (5/5) | FAIL (0/12) | Incomplete |
| `c3_decoupled_static` | Exact Q1 C++ transfer; 1-frame linear-diffusion L2 estimator (no reaction/outliers/frames 1–2) | **0.0** | 22/39 | PASS (5/5) | PASS (12/12) | PASS (5/5) | FAIL (0/12) | 0.1326 / 0.0362 / 0.0610 / 0.0463 / 0.4079 (0/5) |
| `c4_strong_competent` | Exact Q1 C++ transfer; full 3-frame nonlinear PDE adjoint + Huber/Cauchy robust loss + joint affine drift + biharmonic smoothness + reweighted L1 | **0.0** | 22/39 | PASS (5/5) | PASS (12/12) | PASS (5/5) | FAIL (0/12) | 0.0441 / 0.0102 / 0.0275 / 0.00433 / 0.0693 (0/5) |
| `c5_parametric_linear_l2` | Exact Q1 C++ transfer; parametric `sites` elliptical Gaussian Gauss-Newton + joint affine drift, but linearized diffusion + L2 loss | **0.0** | 22/39 | PASS (5/5) | PASS (12/12) | PASS (5/5) | FAIL (0/12) | 0.0846 / 0.0140 / 0.0428 / 0.0178 / 0.1587 (0/5) |

All 5 wrong controls scored **0.0**, with both strong baselines (`c4_strong_competent` and `c5_parametric_linear_l2`) failing all 5 pooled metrics and all 12 regimes across all 4 accuracy families (`F4–F7`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, **39/39 PASS**, `0` exceptions, Harbor total runtime `41s`, verifier runtime **`22.273s`** (`verifier.timeout_sec = 600s` = **26.9×** oracle verify time), estimator runtime `10.06s`, Peak RSS `252.8 MiB` (`<= 3072 MiB`), determinism `max_abs_diff = 0.000e+00`, multigrid PCG `max_iters = 5–7 / 30`.
- **Harbor `nop`**: `reward = 0.0`, **3/39 PASS**, `0` exceptions, Harbor total runtime `23s`, verifier runtime `7.306s`.

### Oracle Quantitative Headroom Table (12 Regimes, `B=128` each = 1,536 Preparations)

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Per-Regime Limit | Worst-Regime Headroom | `c4_strong_competent` Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Core** | `0.017228` | `0.026400` | **+34.7%** | `0.023472` (`R06`) | `0.030900` | **+24.0%** | `0.044114` (`-67.1%`) |
| **Spill** | `0.001993` | `0.003360` | **+40.7%** | `0.002475` (`R12`) | `0.004000` | **+38.1%** | `0.010225` (`-204.3%`) |
| **Edge** | `0.008901` | `0.012860` | **+30.8%** | `0.011456` (`R06/R12`) | `0.015650` | **+26.8%** | `0.027517` (`-114.0%`) |
| **Late** | `0.001985` | `0.002490` | **+20.3%** | `0.002600` (`R12`) | `0.003620` | **+28.2%** | `0.004326` (`-73.7%`) |
| **Charge** | `0.022157` | `0.035500` | **+37.6%** | `0.028432` (`R06`) | `0.043800` | **+35.1%** | `0.069254` (`-95.1%`) |

All continuous axes exhibit fair `>= 20.3%` oracle headroom (`20.3%` on binding pooled `Late`, `24.0%` on binding worst-regime `Core`), while strong classical and linearized-parametric baselines fail decisively across all 5 axes. Temporary Docker image `bmebench-b-bme-253-cmame-an-agglomeration-based-multi:verify` has been removed with zero orphaned containers.

## 5. Verdict
**`ready_for_c`**
