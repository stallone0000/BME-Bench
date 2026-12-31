# Role B Blind Independent Verifier Report (Round 2)

- **Task ID**: `bme-291-medicalimage-physics-informed-grap`
- **Theme / Stack**: `T06_CPS` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`)
- **Blind Independence**: Full hidden verifier (`tests/test.sh` + `tests/verifier.py`) designed, implemented, and calibrated strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` at any point.

## 1. Pre-Check & Authenticity Audit

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. All 8 public files match the SHA-256 checksums in `PUBLIC-HANDOFF.md`, contain zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, or symlinks.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and `CUDA_VISIBLE_DEVICES=""`, and runs offline on CPU.
- **Real-BME-Systems Authenticity**: Verified. The task directly exercises the upstream 3D carotid lumen graph operators (`compute_jacobian`, `compute_laplacian`, `scatter`, `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, `compute_momentum_residual`, `rho=1060`, `mu=0.004`) inside `/workspace/main.py` and `/workspace/transforms/fem.py` under dual-VENC wrapped complex PC-MRI acquisition with 5-parameter per-slab physics `(t, alpha, beta, b, g)`, coherent intra-section aliasing (`fold`), quadratic scanner background offset with up to 21% static outliers, phase outliers, localized shifting jets coinciding with blind gaps, strict flux conservation, and no-slip walls.
- **Contract Consistency**: All 42 ceilings (`R01..R06` + `Pooled` across `Jet`, `Secondary`, `Wall`, `Continuity`, `Momentum`, `Blind`), physical tolerances (`max_speed <= 2.5`, `wall_speed <= 1e-9`, per-section `flux_err <= 1e-5`), diagnostic tolerances (`1e-8 + 1e-9 * |indep|`), stage/repeatability tolerance (`<= 1e-12`), and resource budgets (`<= 580s`, `<= 3 GiB RSS`, `1` BLAS thread) are unambiguous and enforced verbatim.

## 2. Independent Hidden Verifier Architecture (`tests/`)

- **`tests/test.sh`** (SHA-256 `38ae0e20874f566ba9a5c6ba4e210f0b8203b21e8894ae0c8bbbbb9c5b5e8c4b`):
  Enforces `PYTHONDONTWRITEBYTECODE=1`, single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `BLIS_NUM_THREADS=1`), outer 590 s `timeout --kill-after=5`, `trap cleanup EXIT`, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission on any crash/timeout.
- **`tests/verifier.py`** (SHA-256 `d866fa63d9dd862eadaceb161f35e5843c06e631ae45a73ab4036d08dc86cc75`):
  1. **Static & Runtime Anti-Bypass (`integrity_and_anti_bypass`, 16 checks)**: Verifies exact byte prefixes and SHA-256 up to `# --- implementation ---\n` in `main.py` and `transforms/fem.py`, exact SHA-256 of fixed files (`smoke.py`, `CONTRACT.md`, `transforms/__init__.py`), and unpatched bytecode (`co_code`) of all 9 fixed pipeline functions (`estimate`, `diagnostics`, `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, `compute_momentum_residual`, `scatter`, `compute_jacobian`, `compute_laplacian`) after import.
  2. **Privilege Isolation & Stdout/Read-Only Guards**: Locks `/tests` (`0700`), forks a fresh worker that drops privileges to `nobody` (`65534:65534`) before importing `/workspace`, strips `/tests` from `sys.path`, captures fd-1 stdout to verify zero candidate stdout bytes, locks all NumPy arrays in `data` and `corrected` read-only (`write=False`), checks input immutability, and returns results over an inherited pipe.
  3. **Interface, Stage Equivalence & Repeatability (`interface_stages_and_repeatability`, 9 checks)**: Evaluates 3 dedicated stage-consistency vessels (`R01`, `R04`, `R06`) through both `main.estimate(data)` and direct `background` + `reconstruct` (`max_abs_diff <= 1e-12`), plus 4 repeat calls selected from the interleaved 480-case stream re-run in permuted order (`max_abs_diff <= 1e-12`), plus zero-stdout and crash-free checks.
  4. **Physical & Diagnostic Invariants (`physical_and_diagnostic_invariants`, 2 aggregate checks over all 480 vessels)**: On every reconstruction verifies finite `float64` shapes, max speed `<= 2.5` m/s, max wall speed `<= 1e-9` m/s, all 25 section fluxes `<= 1e-5`, and exact agreement of `(C, M, T)` against independent graph operator evaluation within `1e-8 + 1e-9 * |indep|`.
  5. **Resource & Runtime Budget (`resource_and_runtime_budget`, 2 checks)**: Enforces `runtime_sec <= 580.0 s` and `peak_rss <= 3072 MiB`.
  6. **Six Adversarial Clinical/Physical Regimes + Pooled (`R01..R06` × 80 vessels = 480 scored vessels, 42 SLA checks)**:
     - Exact closed-form incompressible 3D carotid lumen flow combining parabolic + blunted axial flow, dipole skew, radial skew variation, quadrupolar distortion, exact no-slip incompressible redistribution, swirl, Dean paired vortices, smooth axial evolution, and localized 2–4 mm (1 SD) lateral jet shifts and circulation bumps peaking several sections apart.
     - Full 5-parameter per-`(slab, channel)` acquisition `(t, alpha, beta, b, g)` with coherent intra-section non-reciprocal shared-donor folding (evaluated before masking even on blind donors), spatially varying partial-volume `gain` and noise `sigma`, degree-2 polynomial scanner background with up to 21% gross static outliers, up to 15% phase outliers preserving plausible magnitude, correlated blind gaps concentrated on the shifting jet, and random node permutations per vessel.
     - Regimes: `R01` mixed acquisition effects, `R02` stronger folding and partial volume, `R03` fast stenotic jet, `R04` high curvature and motion, `R05` sparse noisy acquisitions, `R06` combined stress, plus `Pooled` across all 480 vessels.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Run | Harbor Exceptions | Reward | Checks Passed | Verify Runtime | Timeout Ratio (`600s`) | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | 0 | `1.0` | `71 / 71` | `106.64 s` | `5.63×` (`>= 4×`) | `72.27 MiB` |
| `nop` | 0 | `0.0` | `19 / 71` | `0.038 s` | — | `53.52 MiB` |

### Oracle Continuous SLA Headroom Table (42 / 42 Passed, Min Headroom = `15.63%`)

| Group | Jet (Oracle / Ceil / Headroom) | Secondary | Wall | Continuity | Momentum | Blind |
|---|---|---|---|---|---|---|
| `R01` | `0.008068 / 0.009848 (+18.1%)` | `0.006683 / 0.009583 (+30.3%)` | `0.009337 / 0.011784 (+20.8%)` | `0.001213 / 0.001541 (+21.3%)` | `0.003490 / 0.005178 (+32.6%)` | `0.010355 / 0.016414 (+36.9%)` |
| `R02` | `0.009553 / 0.011323 (+15.6%)` | `0.007961 / 0.011006 (+27.7%)` | `0.011490 / 0.013674 (+16.0%)` | `0.001464 / 0.001764 (+17.0%)` | `0.004003 / 0.005835 (+31.4%)` | `0.012390 / 0.018141 (+31.7%)` |
| `R03` | `0.007250 / 0.008654 (+16.2%)` | `0.006406 / 0.008503 (+24.7%)` | `0.008889 / 0.010606 (+16.2%)` | `0.001201 / 0.001464 (+18.0%)` | `0.003006 / 0.004189 (+28.2%)` | `0.009344 / 0.014302 (+34.7%)` |
| `R04` | `0.007816 / 0.010752 (+27.3%)` | `0.006912 / 0.010547 (+34.5%)` | `0.009664 / 0.012804 (+24.5%)` | `0.001262 / 0.001718 (+26.5%)` | `0.003626 / 0.005858 (+38.1%)` | `0.010644 / 0.017875 (+40.5%)` |
| `R05` | `0.009174 / 0.011119 (+17.5%)` | `0.007698 / 0.010804 (+28.8%)` | `0.010616 / 0.013302 (+20.2%)` | `0.001393 / 0.001724 (+19.2%)` | `0.003811 / 0.005755 (+33.8%)` | `0.011768 / 0.018135 (+35.1%)` |
| `R06` | `0.009722 / 0.012380 (+21.5%)` | `0.008200 / 0.012217 (+32.9%)` | `0.011160 / 0.015057 (+25.9%)` | `0.001454 / 0.002006 (+27.5%)` | `0.003953 / 0.006403 (+38.3%)` | `0.012397 / 0.020626 (+39.9%)` |
| `Pooled` | `0.008597 / 0.010497 (+18.1%)` | `0.007310 / 0.010265 (+28.8%)` | `0.010192 / 0.012651 (+19.4%)` | `0.001331 / 0.001674 (+20.5%)` | `0.003648 / 0.005442 (+33.0%)` | `0.011149 / 0.017282 (+35.5%)` |

All 42 continuous metrics satisfy `>= 15%` oracle headroom (`15.63%` minimum at `R02.Jet`), with pooled binding axes (`Jet +18.1%`, `Wall +19.4%`, `Continuity +20.5%`) squarely in the `15%–24%` sweet spot.

## 4. Independent Wrong-Control Discrimination Matrix (5 / 5 Failed `0.0`)

All controls are stored privately in `authoring/bme-291-medicalimage-physics-informed-grap/b-controls-r2/` and evaluated against the exact frozen `tests/verifier.py`:

| Control | Description | Reward | Checks Passed | Failed Families | Runtime / RSS | Pooled `Jet` / `Secondary` / `Wall` / `Cont` / `Mom` / `Blind` |
|---|---|---:|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `19 / 71` | `9 / 11` | `0.039 s` / `53.4 MiB` | N/A (interface crash) |
| `ctrl2_standalone_bypass` | Monkey-patches `main.diagnostics` bypassing upstream graph ops | `0.0` | `19 / 71` | `10 / 11` | `0.023 s` / `44.2 MiB` | N/A (caught by bytecode anti-bypass check `15/16`) |
| `ctrl3_naive_decoupled` | Robust IRLS background + dual-VENC unwrapping + polynomial fit ignoring `(t, alpha, beta, b, g)` | `0.0` | `28 / 71` | `8 / 11` | `24.52 s` / `64.7 MiB` | `0.2183 / 0.1052 / 0.1197 / 0.0552 / 0.0518 / 0.1615` (`0/42` SLAs) |
| `ctrl4a_r1_winner_strategy` | Archived Round-1 winning strategy: robust quadratic bg + complex IRLS with per-slab `(t, b)` + divergence-free Legendre basis, ignoring `(alpha, beta)` & coherent folding `g` | `0.0` | `28 / 71` | `8 / 11` | `40.17 s` / `65.7 MiB` | `0.0806 / 0.0454 / 0.0627 / 0.0091 / 0.0187 / 0.0710` (`0/42` SLAs) |
| `ctrl4b_strong_competent_baseline` | Full Round-2-aware solver: robust IRLS quadratic bg + all 5 slab params `(t, alpha, beta, b, g)` via L-BFGS-B + coherent donor-coupled Gauss-Newton + exact divergence-free global degree-3 polynomial basis + exact flux & no-slip | `0.0` | `29 / 71` | `7 / 11` | `99.37 s` / `78.6 MiB` | `0.0231 / 0.0195 / 0.0252 / 0.0032 / 0.0092 / 0.0379` (`0/42` SLAs; passed `16/16` integrity, `9/9` interface, `2/2` physics, `2/2` budget) |

### Strong-Competent-Baseline vs Oracle vs Ceiling Summary (`Pooled_480_vessels`)

| Metric | Oracle | Ceiling | Oracle Headroom | `ctrl4b_strong_competent_baseline` | `ctrl4a_r1_winner_strategy` |
|---|---:|---:|---:|---:|---:|
| `Jet` | `0.008597` | `0.010497` | `+18.1%` | `0.02308` (`2.20×` ceil, FAIL) | `0.08060` (`7.68×` ceil, FAIL) |
| `Secondary` | `0.007310` | `0.010265` | `+28.8%` | `0.01953` (`1.90×` ceil, FAIL) | `0.04541` (`4.42×` ceil, FAIL) |
| `Wall` | `0.010192` | `0.012651` | `+19.4%` | `0.02521` (`1.99×` ceil, FAIL) | `0.06265` (`4.95×` ceil, FAIL) |
| `Continuity` | `0.001331` | `0.001674` | `+20.5%` | `0.00317` (`1.89×` ceil, FAIL) | `0.00910` (`5.44×` ceil, FAIL) |
| `Momentum` | `0.003648` | `0.005442` | `+33.0%` | `0.00916` (`1.68×` ceil, FAIL) | `0.01873` (`3.44×` ceil, FAIL) |
| `Blind` | `0.011149` | `0.017282` | `+35.5%` | `0.03788` (`2.19×` ceil, FAIL) | `0.07101` (`4.11×` ceil, FAIL) |

## 5. Hygiene & Readiness Verdict

- Temporary verification Docker image `bmebench-b-bme-291-medicalimage-physics-informed-grap:verify` removed; zero orphaned containers remain.
- `tasks/bme-291-medicalimage-physics-informed-grap/tests/` contains only `test.sh` and `verifier.py` (plain text, executable, zero artifacts/leaks).
- **Status**: `ready_for_c`.
