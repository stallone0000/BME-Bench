# Role B Independent Verification Report — `bme-253-cmame-an-agglomeration-based-multi` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Audit

- **Day-1 Anonymity & Integrity**: All public task files (`instruction.md`, `task.toml`, `environment/*`) match the SHA-256 manifest in `PUBLIC-HANDOFF.md`, are valid UTF-8, and contain zero paper titles, author identities, venue/DOI/arXiv/GitHub URLs, private hostnames/usernames, or internal paths. Collective Apache-2.0 / LGPL-2.1 license terms are preserved.
- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets two-thread BLAS/OMP env vars, compiles `/opt/sheet.so`, and freezes `/opt/fixed/{sheet.py, transfer.cc, batch.py}`. `task.toml` enforces `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 3072`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Verified authentic end-to-end biomedical physics system combining upstream C++ Boost R-tree Q1 agglomeration-multigrid transfer (`poly_utils.h`), 2D cardiac monodomain ionic kinetics (`native.cc`, `/opt/sheet.so`), SIPG DG finite-element diffusion (`sheet.py`), two-level preconditioned CG replay, and coupled multi-exposure optical-mapping inverse reconstruction under camera shifts, spatial sensitivity fields, additive drift, occlusions, and intermittent contact failure.
- **Contract Clarity**: `CONTRACT.md` is unambiguous across submission boundary, Q1 transfer exactness (`1, X, Y, XY <= 1e-10`), two-level PCG replay (`<= 1e-8` in `<= 30` iters, Cholesky on `P^T A P`, insulation `<= 1e-5`, stability `[-0.2, 1.25]`), and all 12 unrounded accuracy locks.

---

## 2. Independent Hidden Verifier Design (`tests/test.sh`, `tests/verify.py`)

Written strictly from `CONTRACT.md` and `PUBLIC-HANDOFF.md` before inspecting `solution/`:

- **Isolated Clean-Room Execution**: Copies ONLY `/workspace/poly_utils.h` and `/workspace/estimate.py` alongside immutable `/opt/fixed/{sheet.py, transfer.cc, batch.py}` into a temporary run directory (cleaned via `finally` and `trap cleanup EXIT`). Ground truth stays exclusively in verifier process memory and is never written to disk.
- **Runtime Hygiene & Anti-Bypass**:
  - Compiles `g++ -std=c++17 -O2 transfer.cc -o out/transfer` and runs `batch.py transfer 16`.
  - Verifies submitted `sheet::partition(16)` matches `/opt/sheet.so` (`sheet.groups(16)`) identically.
  - Verifies exact Q1 bilinear reproduction of `1, X, Y, XY` (`<= 1e-10`) on every agglomerate group in global cell-width coordinates.
  - Runs `recover()` in a single isolated Python interpreter on all 8 batches (`n=16, B=192`) with an audit hook armed during `recover()` blocking `subprocess.Popen`, `os.system`, `os.posix_spawn`, `os.fork`, `os.exec`, and `socket.connect`, verifying no stray persistent files and combined peak RSS `<= 3072 MiB`.
  - Verifies determinism on 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`) across two independent runs on a `B=8` slice (`max_diff <= 1e-10`).
- **Ten Structured Hidden Test Families (71 Mandatory Checks)**:
  1. `transfer_and_interface` (9 checks): submission files, unchanged partition, transfer compile, transfer byte size/finiteness, Q1 reproduction, estimator execution/bounds, no stray files, 2-thread determinism, 3 GiB RSS budget.
  2. `r0_balanced_moderate` (`dt=0.00019, rx=0.26, ry=0.20, blur=0.66, noise=0.0075, sites=4, miss=16%, occ=3x3, out=2.8%`) — 7 checks (PCG replay + stability + 6 metrics).
  3. `r1_aniso_x_fast` (`dt=0.00023, rx=0.72, ry=0.11, blur=0.70, noise=0.0075, sites=5, miss=18%, occ=3x3, out=3.0%`) — 7 checks.
  4. `r2_aniso_y_high_blur` (`dt=0.00022, rx=0.12, ry=0.64, blur=0.90, noise=0.0065, sites=4, miss=12%, occ=3x3, out=2.8%`) — 7 checks.
  5. `r3_heavy_missing_occ` (`dt=0.00017, rx=0.16, ry=0.22, blur=0.64, noise=0.0088, sites=4, miss=28%, occ=3x3, d_std=0.026, out=2.5%`) — 7 checks.
  6. `r4_high_outliers_skew` (`dt=0.00024, rx=0.40, ry=0.36, blur=0.62, noise=0.0082, sites=5, aspect<=1.80, out=6.5%`) — 7 checks.
  7. `r5_fast_diff_high_pre` (`dt=0.00026, rx=0.52, ry=0.44, blur=0.76, noise=0.0072, sites=4, u_peak~0.22, w_slope=2.8`) — 7 checks.
  8. `r6_slow_diff_noisy_compact` (`dt=0.00015, rx=0.08, ry=0.14, blur=0.58, noise=0.0105, sites=5, s_max=0.64, miss=22%, out=4.2%`) — 7 checks.
  9. `r7_combined_aniso_asym` (`dt=0.00022, rx=0.18, ry=0.56, blur=0.75, noise=0.0080, sites=5, alpha in [0.11, 0.15], miss=19%, out=3.4%`) — 7 checks.
  10. `pooled_accuracy` (6 checks): unweighted 8-regime pooled means for `Core`, `Spill`, `Loss`, `Intact`, `Late`, `Charge`.

Independent generator characteristics: continuous Q1 vertex-sampled bilinear pre-activation fields (distinct from piecewise-constant cell sampling), independent seeds (`71001..78008`), independent 8-regime parameter tuples, randomized shoulder displacement angles `sh_phi ~ U(0, 2pi)`, displacements `U(1.05, 1.55)`, and shoulder widths `U(0.90, 1.12)`.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Harbor Run | Reward | Checks Passed | Exceptions | Verifier Sec | Timeout Budget Ratio | Combined Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | **71 / 71** | 0 | **65.79 s** | **9.12×** (`600 s`) | **810.42 MiB** (`<= 3072`) |
| `nop` | **0.0** | **6 / 71** | 0 | **9.98 s** | — | 119.61 MiB |

### Oracle Headroom Table (All 12 Continuous Locks)

| Metric | Pooled Value | Pooled Limit | Pooled Headroom | Worst-Regime Value | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Core** | 0.015638 | 0.019400 | **+19.39%** | 0.017235 | 0.021400 | **+19.46%** |
| **Spill** | 0.001664 | 0.002150 | **+22.60%** | 0.001913 | 0.002540 | **+24.70%** |
| **Loss** | 0.002683 | 0.003300 | **+18.70%** | 0.002935 | 0.003860 | **+23.97%** |
| **Intact** | 0.001380 | 0.001740 | **+20.67%** | 0.001545 | 0.001990 | **+22.36%** |
| **Late** | 0.002766 | 0.003420 | **+19.11%** | 0.003412 | 0.004500 | **+24.18%** |
| **Charge** | 0.027983 | 0.034900 | **+19.82%** | 0.030038 | 0.040000 | **+24.91%** |

### Per-Regime Oracle Performance & Two-Level PCG Replay

| Regime | Core | Spill | Loss | Intact | Late | Charge | Max PCG Iters | Max Rel Res | Max Insulation Imb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r0_balanced_moderate` | 0.012765 | 0.001269 | 0.002483 | 0.001294 | 0.002455 | 0.026589 | 5 | 7.80e-09 | 4.66e-08 |
| `r1_aniso_x_fast` | 0.016274 | 0.001840 | 0.002616 | 0.001394 | 0.002692 | 0.026635 | 5 | 5.94e-09 | 1.28e-08 |
| `r2_aniso_y_high_blur` | 0.015161 | 0.001594 | 0.002741 | 0.001309 | 0.002493 | 0.027132 | 5 | 6.73e-09 | 1.94e-08 |
| `r3_heavy_missing_occ` | 0.014847 | 0.001538 | 0.002550 | 0.001283 | 0.002414 | 0.029425 | 5 | 7.49e-09 | 2.73e-08 |
| `r4_high_outliers_skew` | 0.017098 | 0.001908 | 0.002935 | 0.001545 | 0.002874 | 0.027915 | 5 | 7.57e-09 | 5.97e-08 |
| `r5_fast_diff_high_pre` | 0.015759 | 0.001646 | 0.002538 | 0.001344 | 0.002608 | 0.027642 | 5 | 8.65e-09 | 4.59e-08 |
| `r6_slow_diff_noisy_compact` | 0.015962 | 0.001605 | 0.002697 | 0.001397 | 0.003412 | 0.030038 | 5 | 8.20e-09 | 3.27e-08 |
| `r7_combined_aniso_asym` | 0.017235 | 0.001913 | 0.002902 | 0.001476 | 0.003183 | 0.028488 | 5 | 7.90e-09 | 5.05e-08 |

Transfer Q1 reproduction max absolute error: `0.000e+00`. Determinism check (`B=8`, 2 CPU threads): `max_diff = 0.000e+00`.

---

## 4. Discrimination Matrix (7 Independent Round-1 Wrong Controls)

All controls were run offline in Docker (`--cpus=2 --network=none --memory=3g`, 2 BLAS/OMP threads) via `b-controls/run_r1_controls.py` against `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Core | Pooled Spill | Pooled Loss | Pooled Intact | Pooled Late | Pooled Charge |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r1_c1_nop` | Untouched starter workspace | **0.0** | 6 / 71 | 10 / 10 | — | — | — | — | — | — |
| `r1_c2_standalone_bypass` | Constant-0.25 transfer bypassing Q1 bilinear injection | **0.0** | 8 / 71 | 10 / 10 | — | — | — | — | — | — |
| `r1_c3_decoupled_static` | Valid Q1 transfer + masked frame-0 static deconvolution | **0.0** | 17 / 71 | 9 / 10 | 0.22160 | 0.02098 | 0.04755 | 0.03325 | 0.05104 | 0.49442 |
| `r1_c4_strong_per_shot_nonlinear` | Full nonlinear 3-step DG + camera shift/gain/3 planes + robust IRLS + cubic skew, independent per shot | **0.0** | 18 / 71 | 9 / 10 | 0.03113 | 0.00310 | 0.01320 | 0.00923 | 0.00615 | 0.06160 |
| `r1_c5_quartet_unconstrained_amps` | Strong quartet-coupled shared geometry + optical shift/gain/planes + nonlinear DG + 4 unconstrained private amplitudes | **0.0** | 50 / 71 | 9 / 10 | 0.01844 | 0.00170 | **0.00431** | **0.00300** | **0.00415** | **0.03733** |
| `r1_c6_quartet_uniform_average` | Strong quartet-coupled shared geometry + optical shift/gain/planes + uniform cross-shot amplitude shrinkage (no fault isolation) | **0.0** | 33 / 71 | 9 / 10 | **0.02731** | **0.00221** | **0.01070** | 0.00157 | **0.00584** | **0.05052** |
| `r1_c7_r0_winner_archived` | Archived Round-0 winning `gpt-6.2-sol medium` submission (`a-controls/r0_winner`) | **0.0** | 17 / 71 | 9 / 10 | 0.10111 | 0.01106 | 0.04266 | 0.03148 | 0.02247 | 0.24067 |

Key discrimination takeaways:
- `r1_c5` vs `r1_c6` proves the core clinical/optical trade-off is strictly enforced: unconstrained quartet amplitudes pass `Core`/`Spill` but fail `Intact` (+72% over cap), `Loss` (+31% over cap), `Late`, and `Charge` in all 8 regimes; uniform cross-shot shrinkage passes `Intact` but explodes `Loss` to `0.01070` (3.24× over cap) while failing `Core`, `Spill`, `Late`, and `Charge` in all 8 regimes.
- The archived Round-0 winning solver (`r1_c7_r0_winner_archived`) fails all 6 pooled metrics and all 8 regimes by 6×–18× (`reward = 0.0`).

---

## 5. Verdict

All blind verification, Real-BME-Systems authenticity, Harbor 0.28.0 double baseline (`oracle = 1.0`, `nop = 0.0`), oracle headroom (`+18.7%` to `+24.9%`), timing (`9.12×` margin), memory (`810 MiB / 3072 MiB`), and 7-control discrimination requirements pass cleanly. Task is **ready for Role C**.
