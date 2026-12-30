# Role B Independent Verifier Report — `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected strictly prior to designing and implementing the independent hidden verifier (and strictly prior to reading `solution/`).

- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, hostnames, personal accounts, internal paths, or mirror strings appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. The upstream MIT copyright notice in `LICENSE`, `grid.hpp`, and `discretize_grid.cpp` remains intact.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets single-threaded BLAS defaults (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), and runs `python3 smoke.py && rm grid.so`. `task.toml` enforces `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 1200.0`.
- **Real-BME-Systems Authenticity**: Authentic 4D short-axis cardiac cine MRI inverse problem coupled directly to the upstream C++17 volumetric Gaussian discretization kernel (`grid.hpp` / `discretize_grid.cpp` / `native.py`). Requires repairing all 13 analytical derivatives in C++17 (including zero-peak and nonsymmetric precision handling) and inverting coupled myocardial continuum mechanics (`G`, `J`, isochoric `F`, rotated `Sigma`, spin-conserving `a/J`), material-following SPAMM preparation/T1 recovery (`m[k,n]`), through-plane slice profile (`profile`), temporal exposure mixing (`mix`), abrupt signed receiver drift (`b[t]`), circular-roll phase-encode ghosts, Gaussian noise, sparse impulses, and missing blocks/planes.
- **Contract Consistency**: `environment/CONTRACT.md` is unambiguous and mathematically consistent across all forward equations, safety bounds, native operator tolerances, and accuracy aggregations.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The verifier runs natively inside the Harbor 0.28.0 `main` container (no `tests/Dockerfile`, offline, `trap cleanup EXIT`, 1180 s watchdog inside 1200 s Harbor allocation):

- `tests/test.sh`: Watchdog wrapper setting single-threaded BLAS env vars, running `verify_submission.py`, guaranteeing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on any crash/timeout, and cleaning temporary artifacts on exit.
- `tests/ref_kernel.cpp`: Independent C++17 reference implementation of `ref_render` and `ref_backward` (exact `grid.hpp` boundary traversal, explicit `exp(power)` for zero-peak `dL/dpeak`, symmetrized `0.5*(P + P^T) r` for nonsymmetric `dL/dC`, independent 9-entry `dL/dP`), compiled into a root-only `0700` directory.
- `tests/phantom_suite.py`: Deterministic 24-sequence (4 regimes × 6 sequences) 4D left-ventricular short-axis myocardium phantom generator (`T=7, D=15, H=36, W=38, N=144, M=24`, fixed RNG seeds `20260701 + 1000*regime + 37*seq_idx`) plus 5 adversarial native probes (`zero_peak`, `nonsymmetric_precision`, `rotated_anisotropic_multi`, `exact_boundaries`, `empty_intersections`).
- `tests/worker_runner.py`: Executed as unprivileged `nobody` (`65534:65534`) in an isolated temp workspace containing only the 4 submitted files (`discretize_grid.cpp`, `grid.hpp`, `native.py`, `motion.py`), while `/tests` is temporarily locked `0700` so ground truth and reference binaries are inaccessible. Wraps the compiled `CDLL` in `MonitoredLib` intercepting both `__getattr__` and `__getitem__` for public symbols (allowing custom exported C symbols while blocking private `_handle` escapes) and counting calls per sequence.
- `tests/verify_submission.py`: Evaluates **86 mandatory hidden checks** across **10 distinct hidden families**.

### Hidden Families (10 Families, 86 Checks Total)

| # | Family | Cases | What Is Verified |
|---|---|---:|---|
| 1 | `submission_integrity` | 3 | Regular non-symlink files, exact SHA-256 of immutable `grid.hpp` & `native.py`, clean C++17 build & import |
| 2 | `native_operator_probes` | 5 | `zero_peak`, `nonsymmetric_precision`, `rotated_anisotropic_multi`, `exact_boundaries`, `empty_intersections` (`<= 1e-8*(1+|ref|)` + input immutability) |
| 3 | `runtime_isolation_and_anti_bypass` | 5 | `>= 1` public `lib` call on every sequence + repeat, case input immutability, zero workspace side-effect files, peak RSS `<= 3072 MiB` & wall time `<= 1140 s`, repeat determinism & zero cross-case drift (`<= 1e-12`) |
| 4 | `biomechanical_and_output_safety` | 24 | Exact shapes/float64/finite, `d in [-14,14]`, `d[0]==0`, `s in [0.55,1.60]`, `s[0]==1`, `|prod(s)-1| <= 1e-10`, `a in [0.04,1.0]`, `0.40 <= J <= 1.60` at all frames and all 1/4, 1/2, 3/4 linear checkpoints |
| 5 | `fitted_geometry_native_checks` | 24 | Candidate `native.render` and `native.backward` verified against independent C++ reference across all 24 × 7 = 168 fitted equilibrium frames with `cotangent = cine[k] - V[k]` (`<= 1e-8*(1+|ref|)`) |
| 6 | `regime_0_tagged_throughplane` | 5 | Strong SPAMM tagging (`depth 0.36–0.48`), wide through-plane slice profile, receiver drift, ghosts, impulses; Q-weighted RMS on all 5 axes |
| 7 | `regime_1_temporal_blur_rapid` | 5 | Strong cyclic temporal exposure mixing + rapid systolic/diastolic velocities; Q-weighted RMS on all 5 axes |
| 8 | `regime_2_ghost_impulse_gain` | 5 | High ghost rate (~34% planes, roll 6–14 px, scale 0.15–0.25), dense ± impulses (~2.8%, 0.35–1.30), extreme abrupt `b[t]` jumps; Q-weighted RMS on all 5 axes |
| 9 | `regime_3_missing_dyssynchrony` | 5 | Missing full `(t,z)` planes (2/frame) + spatial blocks + dyssynchronous regional phase lags & strong anisotropy; Q-weighted RMS on all 5 axes |
| 10 | `pooled_accuracy_sla` | 5 | Unweighted arithmetic mean over all 24 sequences on all 5 axes (`tracking`, `intrinsic_shape`, `volume_ratio`, `reconstruction`, `velocity`) |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Both native Harbor baselines completed with **0 Harbor exceptions**:

- **Harbor `oracle`**: `reward.txt = 1.0`, **86/86 checks passed**, verifier time = **147.24 s** (`worker_wall_sec = 145.16 s`), peak RSS = **142.20 MiB** (limit 3072 MiB). Timeout margin: `1200.0 / 147.24 = 8.15×` (`>= 4×` required).
- **Harbor `nop`**: `reward.txt = 0.0`, **24/86 checks passed (62 failed)**, verifier time = **3.62 s**, peak RSS = **97.12 MiB**.

### Oracle Continuous SLA & Headroom Table

| Axis | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime (Q-wtd) Oracle | Worst-Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Tracking (mm) | 0.018005 | 0.03225 | +44.17% | 0.012721 (Reg 3) | 0.01850 | +31.24% |
| Intrinsic shape | 0.001090 | 0.00287 | +62.04% | 0.000873 (Reg 2) | 0.00168 | +48.05% |
| Volume ratio | 0.000632 | 0.00162 | +60.96% | 0.000409 (Reg 2) | 0.00098 | +58.23% |
| Reconstruction | 0.000536 | 0.00119 | +54.92% | 0.000371 (Reg 3) | 0.00068 | +45.41% |
| Velocity (mm/s) | 0.160122 | 0.24700 | +35.17% | **0.112363 (Reg 3)** | **0.14400** | **+21.97%** |

The binding continuous SLA (`worst_regime_q_weighted velocity`) sits at **+21.97% oracle headroom**, squarely inside the `15%–24%` sweet spot, with all 10 continuous gates `>= 15%`.

---

## 4. Discrimination Control Matrix (6 Independent Wrong Controls)

All wrong-control scripts are stored privately in `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/b-controls/` (never inside `tasks/`). Every control was executed in an isolated `--rm --cpus=2 --memory=4g` container against the frozen `/tests/test.sh`.

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Tracking / Vel | Worst-Regime Q-wtd Tracking / Vel |
|---|---|---:|---:|---|---:|---:|
| **Oracle (Harbor)** | Reference solution | **1.0** | **86 / 86** | None | 0.01800 / 0.16012 | 0.01272 / 0.11236 |
| **Control 1: `nop` (Harbor)** | Untouched starter workspace | **0.0** | 24 / 86 | 8/10 (`probes`, `anti_bypass`, `safety`, `fitted_native`, all 5 accuracy) | 2.38181 / 10.3603 | 1.42209 / 6.02240 |
| **Control 2: `standalone-bypass`** | Fixed C++ kernel, feasible pure-Python `motion.py` never calling `lib` | **0.0** | 60 / 86 | 6/10 (`anti_bypass` 4/5, all 5 accuracy 0/5) | 2.61040 / 8.88358 | 1.51073 / 4.98333 |
| **Control 3: `decoupled-naive`** | Fixed C++ kernel + `lib`, frame-by-frame L-BFGS ignoring tagging/profile/mix/gain/ghosts/shape | **0.0** | 37 / 86 | 6/10 (`safety` 0/24, all 5 accuracy 0/5) | 8.10937 / 30.0298 | 4.60967 / 20.2460 |
| **Control 4a: `strong-huber-joint`** | Bug-free full-physics exact-gradient joint L-BFGS-B (tagging, profile, mix, gain, `peak` prior, spatial/temporal reg, Huber loss), no ghost modeling | **0.0** | 61 / 86 | 5/10 (all 5 accuracy families 0/5) | 0.15153 / 1.47940 | 0.12182 / 1.16102 |
| **Control 4b: `strong-ghost-cauchy`** | Ultra-strong full-rank exact-gradient joint L-BFGS-B **with** per-plane ghost detection/subtraction + Cauchy bounded-influence impulse rejection + full tagging/profile/mix/gain, without wall-frame low-rank cardiac mode decomposition | **0.0** | 72 / 86 | 5/10 (`reg0` 4/5, `reg1` 4/5, `reg2` 0/5, `reg3` 1/5, `pooled` 2/5) | **0.03956 (-22.7%)** / **0.37704 (-52.7%)** | **0.02656 (-43.6%)** / **0.24248 (-68.4%)** |
| **Control 5: `r0-winner`** | Archived Round 0 winning solver (`a-controls/r0_winner`) | **0.0** | 37 / 86 | 6/10 (`safety` 0/24, all 5 accuracy 0/5) | 2.19764 / 19.0706 | 1.25223 / 11.5859 |

Even the strongest competent full-physics baseline (`Control 4b`, implementing exact C++ adjoints, exact tagging/profile/mix/receiver-gain physics, ghost subtraction, and Cauchy impulse rejection) fails **0.0** across **all 5 accuracy families**, failing all 5 Q-weighted worst-regime ceilings (`tracking -43.6%`, `intrinsic_shape -21.0%`, `volume_ratio -29.1%`, `reconstruction -5.9%`, `velocity -68.4%`) and 3/5 pooled ceilings (`tracking -22.7%`, `volume_ratio -10.1%`, `velocity -52.7%`). The archived Round 0 winning solver also fails **0.0** (37/86).

## 5. Verdict

`ready_for_c` — All authenticity, anonymity, isolation, anti-bypass, discrimination control (6/6 failed `0.0`), and native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`, 0 exceptions, `8.15×` timeout margin, `+21.97%` binding headroom) requirements are satisfied. Temporary verification Docker images have been removed.
