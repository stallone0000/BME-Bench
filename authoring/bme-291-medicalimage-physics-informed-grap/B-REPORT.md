# Role B Blind Independent Verifier Report — `bme-291-medicalimage-physics-informed-grap`

## 1. Strict Blind Pre-Check & Authenticity Audit

All pre-checks and hidden verifier authoring were performed strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/`.

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified via text audit and SHA-256 verification against `PUBLIC-HANDOFF.md`. Zero paper titles, author names, venues, DOIs, arXiv IDs, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in any public file or hidden verifier script.
- **Container Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` and retains the default root user required by Harbor Codex. No separate `tests/Dockerfile` is used.
- **Real-BME-Systems Authenticity**: Verified authentic 3D carotid peak-systolic phase-contrast MRI velocity reconstruction problem integrated directly into the graph differential operator pipeline (`main.py`: `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, `compute_momentum_residual`, `diagnostics`, `estimate`; `transforms/fem.py`: `scatter`, `compute_jacobian`, `compute_laplacian`, `reconstruct`).
- **Contract Consistency**: All input attributes, physical constraints, diagnostic formulas, tolerances (`1e-8 + 1e-9 * |ref|`), resource limits (`< 3 GiB`, `<= 580s` inside `600s` verifier), and the exact 12-regime + Pooled 6-decimal-place SLA table in `CONTRACT.md` are unambiguous and mutually consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files written in `tasks/bme-291-medicalimage-physics-informed-grap/tests/`:
- `test.sh` (executable): verifies SHA-256 integrity of immutable files (`smoke.py`, `CONTRACT.md`, `transforms/__init__.py`) and exact prefix bytes of `main.py` (1744 bytes) and `transforms/fem.py` (1266 bytes) up to `# --- implementation ---\n`; restricts `/tests` permissions where writable; pipes `run_verifier.py` into a single fresh unprivileged `nobody` Python 3 process (`python3 -B`, `PYTHONPATH=/workspace`, single BLAS/OpenMP/Torch thread, `CUDA_VISIBLE_DEVICES=""`, `timeout 580`); writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`; cleans up temporary files via `trap cleanup EXIT`.
- `run_verifier.py`: deterministically generates 384 unseen 3D carotid segments (`K = 25` cross sections × `84` points = `N = 2100`, randomly shuffled node order, authoritative 13-NN `edge_index`, curved/tapered/bulbed lumen, arbitrary right-handed `axes` and scanner origin, exact 3D divergence-free blunt/asymmetric/secondary flow fields with exact no-slip wall and exact per-section discrete flux `Q`, 2nd-order Cartesian background drift sampled on strictly exterior stationary tissue with gross outliers, dual-VENC wrapped Channel 0 and sparse unwrapped `2.1*sigma` Channel 1, near-wall signal attenuation, vector outliers, and spatially contiguous 3D dropout gaps).

### Verification Checks (81 Total Mandatory Checks)
1. **File & Prefix Integrity (5 checks)**: exact SHA-256 of `smoke.py`, `CONTRACT.md`, `transforms/__init__.py`, and exact immutable prefixes of `main.py` and `transforms/fem.py`.
2. **Interface & Isolation (4 checks)**: clean import, zero stdout on import and during all calls, valid 4-tuple return types / `float64` velocity / shapes / finiteness, read-only input enforcement (`.flags.writeable = False`).
3. **Anti-Bypass & Pipeline Execution (3 checks)**: prefix-compiled bytecode verification of all 9 fixed pipeline functions to catch monkeypatching or post-marker rebinding; direct probe verifying `estimate(data)` agrees with `reconstruct(data, data.measure - background(data)[:, None, :])` (`<= 1e-12`); reverse-order determinism check across 4 regimes (`<= 1e-12`).
4. **Independent Diagnostics & Physical Invariants (2 checks)**: independent verifier recomputation of `(C, M, T)` within `1e-8 + 1e-9 * |ref|` on all 384 cases; per-case enforcement of `max ||u|| <= 2.5`, `max ||u_wall|| <= 1e-9`, and `max_k |Q_k / Q - 1| <= 1e-5`.
5. **Resource Budgets (2 checks)**: peak RSS `<= 3 GiB` and total runtime `<= 580s`.
6. **12 Adversarial Hidden Regimes + Pooled Quantitative SLAs (65 checks)**:

| Regime | Hidden Adversarial Clinical/Physical Regime | Cases |
|---|---|---:|
| R01 | Nominal curved carotid segment with dual-VENC wrapping, moderate outliers & gaps | 32 |
| R02 | Lower-noise carotid baseline with mild near-wall attenuation | 32 |
| R03 | Strong 3D centerline curvature and carotid bulb tapering/flaring (high `slope`) | 32 |
| R04 | Blunt, strongly asymmetric peak-systolic jet with axial skew redistribution | 32 |
| R05 | Strong 2nd-order spatial background drift + 20% gross static-tissue outliers | 32 |
| R06 | Severe low-SNR / high-noise + strong attenuation + 3 large contiguous dropout gaps | 32 |
| R07 | Strong secondary flow (high Dean vortex pairs + axial swirl circulation) | 32 |
| R08 | Low VENC (`~0.36 m/s`) multi-wrap aliasing across rotated scanner axes | 32 |
| R09 | Very sparse Channel 1 coverage (~68% missing) + 3 large contiguous 3D gaps | 32 |
| R10 | Severe near-wall signal attenuation (`gain` drop up to 45% near wall) | 32 |
| R11 | Heavy gross vector outliers (14% in Ch0 & Ch1, 15% in stationary tissue) | 32 |
| R12 | Combined multi-stressor (curvature + bluntness + swirl + drift + low VENC + outliers + gaps) | 32 |
| **Pooled** | Arithmetic mean over all 384 unseen carotid cases | **384** |

---

## 3. Wrong-Control Discrimination Matrix

All controls were executed in fresh `bmebench-b-bme-291-medicalimage-physics-informed-grap:verify` containers (`--rm --cpus=2`, single-threaded BLAS inside `test.sh`) against the frozen `/tests/` suite. Control scripts are stored privately in `authoring/bme-291-medicalimage-physics-informed-grap/b-controls/`.

| Control | Description | Reward | Pass / Total | Pooled `(Field, Sec, Wall, Cont, Mom)` | Primary Failure Modes |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace (`reconstruct` raises `NotImplementedError`) | **0.0** | 13 / 26 | N/A | Interface exception on R01[0]; incomplete evaluation |
| `ctrl2_standalone_bypass` | Rebinds `main.estimate` below marker to bypass `reconstruct` and emit zeros | **0.0** | 14 / 81 | `(1.000, 0.164, 0.868, 0.075, 0.076)` | `pipeline_not_monkeypatched`, `physical_invariants_all_cases`, all 65/65 SLAs |
| `ctrl3_naive_decoupled` | Linear OLS background + Ch1-only per-slice 2D unweighted fit + wall/flux projection | **0.0** | 16 / 81 | `(0.240, 0.193, 0.231, 0.090, 0.122)` | Fails all 65/65 quantitative SLAs across all 12 regimes + Pooled |
| `ctrl4_strong_competent_baseline` | Bug-free robust quadratic Tukey-IRLS background + 3D decoupled `(1-r^2)*poly(uv)*Cheb(z)` solver with iterative dual-VENC unwrapping + Tukey-IRLS outlier rejection + exact wall=0 & flux=Q (no 3D `div(u)=0` coupling) | **0.0** | 55 / 81 | `(0.04107, 0.02583, 0.04293, 0.02001, 0.01654)` | Fails **26/65** SLAs: **12/12 regimes + Pooled on Continuity**, **11/12 regimes + Pooled on Field**, and `R12_Momentum` |
| `ctrl4b_strong_slope_decoupled` | Same ultra-strong decoupled 3D solver PLUS geometry `slope * u_z` prior and flux projection (still no 3D `div(u)=0` coupling) | **0.0** | 55 / 81 | `(0.04087, 0.02529, 0.04258, 0.01981, 0.01627)` | Fails **26/65** SLAs: **12/12 regimes + Pooled on Continuity**, **11/12 regimes + Pooled on Field**, and `R12_Momentum` |

All **5** independent wrong controls scored **`0.0`**, including two genuinely strong, bug-free 3D decoupled baselines that satisfy every interface, diagnostic, determinism, wall no-slip, and flux invariant check.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` with `0` exceptions:
- **Harbor `oracle`**: `reward.txt = 1.0`, `81/81` checks passed, `0` exceptions, `oracle_verify_sec = 63.547s` (`verifier.timeout_sec = 600.0s` = **9.44x** margin, well above `>= 4x`), peak RSS `103.8 MiB` (`< 3072 MiB`), `max_spd = 2.1184 <= 2.5`, `max_wall = 0.000e+00 <= 1e-9`, `max_flux_err = 9.992e-16 <= 1e-5`, reverse-order determinism `max_diff = 0.000e+00`.
- **Harbor `nop`**: `reward.txt = 0.0`, `13/26` checks passed (`13` failed), `0` exceptions, `verify_sec = 0.018s`, peak RSS `67.89 MiB`.

### Oracle Quantitative Performance & Headroom Table (384 Cases)

| Group | Field (Limit) | HR% | Secondary (Limit) | HR% | Wall (Limit) | HR% | Continuity (Limit) | HR% | Momentum (Limit) | HR% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0.021941 (0.034094) | 35.6% | 0.015848 (0.027733) | 42.9% | 0.025082 (0.043748) | 42.7% | 0.004038 (0.008812) | 54.2% | 0.009248 (0.016592) | 44.3% |
| R02 | 0.020886 (0.032390) | 35.5% | 0.015046 (0.028429) | 47.1% | 0.024068 (0.045002) | 46.5% | 0.003860 (0.008996) | 57.1% | 0.008702 (0.015230) | 42.9% |
| R03 | 0.023615 (0.036339) | 35.0% | 0.017722 (0.030082) | 41.1% | 0.027935 (0.048188) | 42.0% | 0.004537 (0.009837) | 53.9% | 0.010372 (0.018384) | 43.6% |
| R04 | 0.024890 (0.037412) | 33.5% | 0.017697 (0.031256) | 43.4% | 0.029018 (0.048656) | 40.4% | 0.004641 (0.009891) | 53.1% | 0.010454 (0.018045) | 42.1% |
| R05 | 0.021628 (0.034297) | 36.9% | 0.015778 (0.027614) | 42.9% | 0.025001 (0.044459) | 43.8% | 0.003956 (0.009203) | 57.0% | 0.009274 (0.016738) | 44.6% |
| R06 | 0.031128 (0.051263) | 39.3% | 0.021788 (0.041234) | 47.2% | 0.036768 (0.067468) | 45.5% | 0.005750 (0.012249) | 53.1% | 0.012256 (0.021963) | 44.2% |
| R07 | 0.024742 (0.036243) | 31.7% | 0.017787 (0.029785) | 40.3% | 0.028215 (0.047887) | 41.1% | 0.004541 (0.009564) | 52.5% | 0.010562 (0.016796) | 37.1% |
| R08 | 0.028005 (0.037112) | **24.5%** | 0.017226 (0.030087) | 42.7% | 0.027855 (0.047800) | 41.7% | 0.004596 (0.009603) | 52.1% | 0.010298 (0.017698) | 41.8% |
| R09 | 0.026321 (0.039262) | 33.0% | 0.019206 (0.031406) | 38.8% | 0.030973 (0.050315) | 38.4% | 0.004714 (0.009932) | 52.5% | 0.011054 (0.018362) | 39.8% |
| R10 | 0.025082 (0.038159) | 34.3% | 0.018096 (0.031501) | 42.6% | 0.029793 (0.051353) | 42.0% | 0.004571 (0.009997) | 54.3% | 0.010176 (0.017977) | 43.4% |
| R11 | 0.025056 (0.037180) | 32.6% | 0.017408 (0.031179) | 44.2% | 0.028826 (0.049960) | 42.3% | 0.004622 (0.009724) | 52.5% | 0.010238 (0.017200) | 40.5% |
| R12 | 0.026982 (0.040879) | 34.0% | 0.019450 (0.034201) | 43.1% | 0.032649 (0.056148) | 41.9% | 0.005160 (0.011035) | 53.2% | 0.011849 (0.019076) | 37.9% |
| **Pooled** | **0.025023 (0.036966)** | **32.3%** | **0.017754 (0.030452)** | **41.7%** | **0.028849 (0.048866)** | **41.0%** | **0.004582 (0.009663)** | **52.6%** | **0.010374 (0.017405)** | **40.4%** |

- **Minimum oracle headroom across all 65 continuous SLAs**: **24.54%** (`R08_Field`), comfortably above the `>= 15%` fairness requirement while decisively failing all strong decoupled baselines (`ctrl4` and `ctrl4b`).
- **Docker cleanup**: Temporary `bmebench-b-bme-291-medicalimage-physics-informed-grap:verify` image removed; zero orphaned containers.

**Verdict**: `ready_for_c`.
