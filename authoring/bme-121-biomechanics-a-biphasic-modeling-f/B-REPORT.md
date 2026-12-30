# Role B Blind Independent Grader & Verification Report — `bme-121-biomechanics-a-biphasic-modeling-f` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit

- **Strict Blind Independence**: Designed, generated, and froze the entire hidden verifier (`tasks/bme-121-biomechanics-a-biphasic-modeling-f/tests/`) strictly from `instruction.md`, `task.toml`, `environment/**` (including `CONTRACT.md` and all C++17 Eigen biphasic FEM sources), and `PUBLIC-HANDOFF.md` without inspecting `solution/` or Role A private reports.
- **Day-1 Anonymity & Provenance Scan**: Verified zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 28 public handoff files match their published SHA-256 digests. Compressed fixture `tests/hidden_suite.json.gz` was built with `gzip -n` (zero filename/timestamp metadata).
- **Container & Real-BME-Systems Authenticity**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-physics-robotics:arm64` and retains default `root` user (Harbor Codex compatible).
  - Authentic computational biomechanics problem built directly on the upstream C++17 Eigen axisymmetric finite-strain biphasic arterial wall FEM solver (`FungIsochoricModel`, `HybridRevisedVolumetricModel`, `DecomposedConstitutiveModel`, `StrainDependentPermeabilityModel`, `GlobalResidualAssembler`, `ArteryProfileCache`).
  - `CONTRACT.md` is unambiguous, self-consistent, and mathematically complete across mechanical equilibrium, untreated calibration acquisition errors, conditioning pulse perfusion assay, coupled binding-mechanics updates, conservation laws, mesh-transfer normalization (`rho`), and all 30 acceptance thresholds.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | Role |
|---|---|
| `tests/test.sh` | Executable Harbor main-container verifier entry point; enforces `chmod 700 /tests`, single-threaded BLAS/OpenMP, cleanup trap, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output. |
| `tests/run_verifier.py` | 7-family verifier orchestrating pristine SHA-256 checks, unprivileged (`nobody`) clean build (`RLIMIT_AS=2600 MiB`, `RLIMIT_FSIZE=64 MiB`, `RLIMIT_CORE=0`), read-only source locking, 25 ms aggregate RSS monitoring (`< 3 GiB`), 2-way concurrent isolated specimen identification, separate bridge execution (`<= 100000` B/response), and full scoring. |
| `tests/auditor.cpp` | Verifier-only C++17 auditor compiled against pristine supplied headers (`GlobalResidualAssembler`, `SolidSkeletonModel`, `FluidModel`) to independently verify residuals, endpoint errors, mid-wall pore pressure, Gauss-point radial/hoop Cauchy stresses, `J > 0`, `0 < phi < 1`, elemental pressure drops, and solid area conservation. |
| `tests/public_manifest.json` | SHA-256 manifest of all 23 immutable supplied files. |
| `tests/hidden_suite.json.gz` | 16 independently generated hidden specimens (4 per kinetic regime) with precomputed `2n`-mesh targets, `n`-mesh uncorrected baselines `D_uncorr`, and exact LP `rho` values (`scipy.optimize.linprog` HiGHS). |

### Hidden Specimen Suite Design (16 Specimens, 4 per Kinetic Regime)

- **Orthogonal Factor Design**: Within every kinetic regime (`luminal_capture`, `outer_capture`, `rapid_fixation`, `slow_washout`), `(mode, lag L)` covers all four combinations `(0,0), (1,1), (0,1), (1,0)` and clock `direction in {-1, +1}` is balanced orthogonally.
- **Mesh & Geometry Diversity**: `n in {16, 18, 20, 22, 24}`, `a0 in [0.265, 0.380] mm`, thickness `b0 - a0 in [0.095, 0.150] mm`, spanning soft/thin to stiff/thick walls across the closed parameter domains, including matched mechanical walls recurring under distinct schedules, clocks, assays, and kinetics.
- **Adversarial Observation Regimes**:
  - Untreated calibration: 15-point scaled/perturbed ramp in non-monotonic & reversal acquisition orders, drifting sinusoidal shared clock (`A in [1.385, 1.445]`, `T in [5.4, 10.6]`, `|B| in [0.006, 0.022]`), optical log-scale drift `d + e*t`, 4 coherent registration outliers clustered in low-load, mid-load, high-load, or spread bands (`11–18.5 sigma`), and 4–5 missing cells across channels 2–4.
  - Conditioning assay: 14-hold multi-pulse/washout schedules, unknown lag `L in {0, 1}`, detector filter `alpha in [0.16, 0.45]`, constant channel offsets in `[-0.0055, 0.0055]`, and 2 corrupted detector rows (`0.016–0.033`).
  - Verified crisp identifiability on all 16 specimens (`cal_mstd <= 2.7e-6`, `assay_kstd <= 3.4e-7`, wrong-lag RMS gap `>= 0.092`).

### Seven Mandatory Hidden Families (61 Total Checks)

1. `integrity_and_clean_build` (5 checks): regular file + `<= 1 MiB` limits on both submissions, 23 immutable SHA-256 checks, unprivileged clean build, read-only locking, symbol verification (`sweep` + `Solver::NewtonMethod`), and `smoke.py` convergence.
2. `solver_equilibria_and_invariants` (8 checks): direct adversarial C++ solver stress tests (`0.8–22.0 kPa`, `mode 0/1`, extreme conditioned saturations `fI=1/fO=0`, `fI=0/fO=1`, `fI=fO=1`, and pressure-reversal path-independence `[2,7,12,17,22,17,12,7,2]` vs fresh `[P/3,2P/3,P]`).
3. `regime_luminal_capture` (10 checks): 4 specimen runs (all 16 holds × 3 steps audited + conservation `<= 1e-6` solid area & `<= 1e-10` tracer mass) + 6 regime-max axis limits.
4. `regime_outer_capture` (10 checks): 4 specimen runs + 6 regime-max axis limits.
5. `regime_rapid_fixation` (10 checks): 4 specimen runs + 6 regime-max axis limits.
6. `regime_slow_washout` (10 checks): 4 specimen runs + 6 regime-max axis limits.
7. `pooled_sla_and_resources` (8 checks): 6 pooled arithmetic mean limits + aggregate RSS `< 3072 MiB` + total verify runtime `<= 565 s`.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Harbor Run | Reward | Exceptions | Passed / Total | Verify Time | Peak Aggregate RSS |
|---|---:|---:|---:|---:|---:|
| `harbor run ... -a oracle` | **1.0** | 0 | **61 / 61** | **19.07 s** (36 s total job; timeout `600 s` = `31.5×`) | **439.43 MiB** (1,033 samples, `< 3072 MiB`) |
| `harbor run ... -a nop` | **0.0** | 0 | **6 / 61** | **5.03 s** (25 s total job) | **282.36 MiB** (239 samples) |

### Oracle Continuous SLA Headroom Table (18.8%–24.7% Sweet Spot)

| Axis | Oracle Pooled Mean | Pooled Limit | Pooled Headroom | Oracle Worst Regime Max | Regime Limit | Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Geometry | `0.61595` | `0.810` | **24.0%** | `0.66930` (`rapid_fixation`) | `0.835` | **19.8%** |
| Flux | `0.53220` | `0.670` | **20.6%** | `0.54393` (`rapid_fixation`) | `0.685` | **20.6%** |
| Uptake | `0.58330` | `0.775` | **24.7%** | `0.61571` (`rapid_fixation`) | `0.795` | **22.6%** |
| Pressure | `1.02555` | `1.285` | **20.2%** | `1.04872` (`slow_washout`) | `1.320` | **20.6%** |
| Radial | `0.99113` | `1.220` | **18.8%** | `1.00146` (`rapid_fixation`) | `1.255` | **20.2%** |
| Hoop | `0.90347` | `1.140` | **20.7%** | `0.93574` (`outer_capture`) | `1.175` | **20.4%** |

---

## 4. Mandatory Discrimination Control Matrix (7 Independent Wrong Controls)

All wrong-control scripts are stored privately in `authoring/bme-121-biomechanics-a-biphasic-modeling-f/b-controls/round1/` (zero control files in `tasks/`). Temporary image `bmebench-b-bme-121-biomechanics-a-biphasic-modeling-f:verify` was removed after testing.

| # | Control | Description | Reward | Pass / Total | Families Failed | Pooled Means `(Geom, Flux, Uptake, Pres, Rad, Hoop)` |
|---|---|---|---:|---:|---:|---|
| 1 | `nop` (Harbor) | Untouched starter workspace | **0.0** | `6 / 61` | 7 / 7 | N/A (solver unconverged) |
| 2a | `ctrl2a_standalone_newton_bypass` | Linearized fake kinematics returning `true` without solving nonlinear FEM residual | **0.0** | `6 / 61` | 7 / 7 | N/A (rejected by residual & smoke audit) |
| 2b | `ctrl2b_tamper_bridge_bypass` | Modifies supplied `bridge.cpp` | **0.0** | `4 / 54` | 7 / 7 | N/A (rejected by SHA-256 integrity gate) |
| 3 | `ctrl3_decoupled_static_naive` | Working C++ Newton solver + soft-L1 mechanical fit ignoring clock, drift, assay, mesh transfer | **0.0** | `31 / 61` | 5 / 7 | `(2027.3, 9085.8, 45242.7, 1208.1, 90.0, 3404.5)` |
| 4 | `ctrl4_r0_exact_mech_only_8vec` | **Round-0 winning strategy upper bound**: working Newton solver + exact latent mechanical 8-vector (nominal binding `(0.012, 0.012, 1.2)`) | **0.0** | `31 / 61` | 5 / 7 | `(1311.7, 9018.8, 45172.5, 1062.8, 69.6, 2715.1)` |
| 5a | `ctrl5a_strong_exact_latent_no_transfer` | **Strong baseline A**: working Newton solver + omniscient exact 11-parameter latent ground truth `m0` (zero ID error), without `2n -> n` mesh transfer | **0.0** | `41 / 61` | 5 / 7 | `(1.1206, 1.1206, 1.1206, 1.1206, 1.0000, 1.1206)` (fails Geom/Flux/Uptake on ALL 4 regimes + pooled!) |
| 5b | `ctrl5b_strong_classical_11param_heuristics` | **Strong baseline B**: working Newton solver + full 11-parameter Cauchy/Huber IRLS (optical drift + constant-period clock `B=0` + assay filter/lag/offsets, without exact outlier mask search & chirp/gauge deconvolution) | **0.0** | `31 / 61` | 5 / 7 | `(911.5, 1014.1, 23566.7, 1046.2, 61.4, 2097.0)` |

---

## 5. Verdict

**`ready_for_c`**: Blind independent verifier passes Harbor `oracle` (`1.0`, `61/61`, `19.07 s`, `439 MiB` peak RSS, `18.8%–24.7%` headroom on all 12 axes), fails Harbor `nop` (`0.0`, `6/61`), and rejects all 7 independent wrong controls (`0.0`), including both the Round-0 mechanical-only winning strategy and strong 11-parameter baselines.
