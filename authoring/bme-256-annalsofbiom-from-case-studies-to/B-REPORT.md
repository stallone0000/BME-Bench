# Role B Independent Verifier & Discrimination Report — `bme-256-annalsofbiom-from-case-studies-to`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all SHA-256 digests of `instruction.md`, `task.toml`, and `environment/*` match `PUBLIC-HANDOFF.md` bit-for-bit. Full regex scan across `instruction.md`, `task.toml`, `environment/`, and `tests/` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared path, or mirror URL leaks.
- **Container & Harbor Architecture**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` with default root user and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`. No separate `tests/Dockerfile` was created; Harbor 0.28.0 mounts `tests/` into `/tests/` inside the `main` container and runs `/tests/test.sh`.
- **Real-BME-Systems Authenticity**: Verified authentic 4D Flow MRI velocity reconstruction pipeline (`Dicoms_to_vtk.process` -> `registered` geometric remap + `background.eddy_current_correction` -> `utils_registered.reconstruct`) solving coupled dual-VENC multi-fold phase unwrapping, robust residual eddy-current & moving-tissue background removal, exact separable Gaussian partial-volume PSF deconvolution with no-slip boundary condition (`r = R`), robust outlier/dropout/artifact handling, and incompressible divergence-free regularization.
- **Contract Consistency**: `environment/CONTRACT.md` is unambiguous, self-consistent in units (`mm`, `mm/s`, `mL/s`, `Pa`, `1/s`, dimensionless OSI), exact blur kernel (`floor(4*sigma+0.5)`, `mode='nearest'`), hard gates, and unrounded inclusive quantitative limits across 12 hidden regimes of 8 scans each.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- `tests/test.sh` (`chmod +x`): Enforces single-threaded native BLAS pools (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`), runs `verify.py` under a `540s` timeout guard with `trap cleanup EXIT`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even under candidate crash or timeout.
- `tests/verify.py` + `tests/worker.py`:
  - **File Integrity & Anti-Tampering (3 checks)**: Verifies `/workspace/utils_registered.py` is a regular file (not symlink) whose SHA-256 differs from the untouched starter (`4ec3dcdb...`), and `/workspace/Dicoms_to_vtk.py` (`6af3c327...`) and `/workspace/background.py` (`f21fe46b...`) match their exact original digests.
  - **Isolated Single-Interpreter Execution**: Copies ONLY candidate's `utils_registered.py` plus verifier's clean byte-identical `ref_env/{Dicoms_to_vtk.py, background.py}` into a fresh temporary working directory. Spawns one persistent worker interpreter communicating via dedicated pipe file descriptors so candidate stdout/stderr cannot corrupt IPC and ground truth `U` never enters the candidate process.
  - **Interface Check (1 check)**: Exercises the `(12, 12, 5, 20)` blank-grid smoke interface and validates all hard gates (`type is np.ndarray`, exact shape, native `float32`/`float64`, finite, exact zero at `r >= R`, speed `<= 3000 mm/s`).
  - **96 Independent Hidden Scans across 12 Adversarial Regimes (96 per-scan hard-gate checks + 6 pooled SLA checks + 5 worst-regime SLA checks)**: Freshly generates all 96 scans inside `verify.py` using exact continuous divergence-free (`div u = 0`) no-slip (`u(r=R) = 0`) 4D aortic flows (`w_core + w_jet + w_rev` plus exact analytic curl of `(1 - rho^2)^2 Psi(x,y,z,t)`), applies exact `CONTRACT.md` separable Gaussian blur (`truncate=4.0, mode='nearest'`), adds regime-specific MRI corruptions, wraps mod `2*VENC`, inverts `Dicoms_to_vtk.registered` geometry, and passes `(raw, magnitude, venc, spacing, dt, radius, sigma)` through `Dicoms_to_vtk.process`.
  - **Determinism & Resource Checks (2 checks)**: Re-runs scan `(0, 0)` after 95 intervening scans in the same persistent interpreter to verify zero persistent scan state (`max_abs_diff <= 1e-4`), and verifies worker peak RSS (`ru_maxrss <= 3072 MiB`).
  - **Total mandatory hidden checks**: `113` (`3` integrity + `1` blank interface + `96` per-scan hard gates + `2` determinism/memory + `6` pooled accuracy + `5` worst-regime accuracy).

## 3. Twelve Independent Adversarial Hidden Regimes (`8` Scans Each = `96` Scans)
| Regime | Primary Stress Focus | Key Physical / Acquisition Parameters |
|---|---|---|
| `R01_baseline_eccentric_aorta` | Baseline eccentric pulsatile aorta | Peak `1250–1580 mm/s`, 2–4 low-VENC folds, moderate blur/eddy |
| `R02_multifold_high_jet` | Severe multi-fold aliasing (both VENCs) | Peak `1800–2200 mm/s`, `venc_low_z 290–380`, `venc_hi_z 1050–1450` (high VENC wraps!) |
| `R03_heavy_partial_volume_shear` | Maximum PSF blur & near-wall WSS | `sxy 0.82–0.90`, `sz 0.65–0.75`, compact lumen `R/d 6.5–6.85` |
| `R04_strong_near_wall_reversal_osi` | Pronounced boundary-layer reversal & OSI | Strong phase-advanced near-wall retrograde mode (`rev_amp 340–480`) |
| `R05_intense_helical_dean_secondary` | Transverse wrapping & Dean/helical swirl | Strong in-plane swirl/Dean vortices (`venc_low_xy 255–340`, transverse folds!) |
| `R06_strong_axial_jet_evolution` | Axial jet migration & 3D continuity | Strong `z`-dependent curl potential (`axial_amp 280–440`) with exact `div u = 0` |
| `R07_static_tissue_motion_contamination` | Coherent moving tissue in `r >= R + 2d` | Localized pulsatile adjacent vessel/myocardium (`amp 210 mm/s`) biasing driver L2 fit |
| `R08_cubic_timevarying_eddy_residual` | Higher-order time-varying eddy residual | Cubic 3D time-varying polynomial bias (`bg3_amp 14–24`) surviving driver `order=2` fit |
| `R09_low_snr_high_venc_ratio` | Low SNR & wide VENC spread | Lower lumen `mag 0.58–0.82`, `venc_hi_z 1850–2380`, elevated phase noise |
| `R10_transient_systolic_signal_loss` | Transient dephasing / slab magnitude dropout | Localized space-time signal dips down to `mag ~ 0.04–0.18` |
| `R11_sparse_outliers_at_good_mag` | Sparse unreliable phase at high magnitude | `4.5%` random wrapped phase corruption independent of high `mag` (`0.82–1.18`) |
| `R12_correlated_artifacts_compound_stress` | Spatially correlated blobs + compound stress | Correlated artifact blobs (`36 mm/s`) + high blur + multi-fold + motion + dropout + outliers |

## 4. Wrong-Control Discrimination Matrix (Final Frozen Verifier)
All 6 private wrong controls (stored under `authoring/.../b-controls/`) were executed through `/tests/test.sh` inside Docker (`--cpus=2`):

| Control | Description | Pass / Total | Reward | Pooled Metrics Failed | Worst-Regime Metrics Failed | Key Failure Mechanism |
|---|---|---:|---:|---|---|---|
| `nop` | Untouched starter `utils_registered.py` | 2 / 3 | `0.0` | Integrity gate | Integrity gate | Starter SHA-256 unchanged |
| `tampered_driver` | Modified `Dicoms_to_vtk.py` | 2 / 3 | `0.0` | Integrity gate | Integrity gate | Fixed-file SHA-256 mismatch |
| `standalone_bypass` | Masked high-VENC pass-through (ignores low-VENC & physics) | 102 / 113 | `0.0` | **6 / 6** (`F=66.85`, `T=18.20`, `J=245.7`, `S=0.487`, `O=0.109`, `C=44.85`) | **5 / 5** | High-VENC noise, aliasing, blur, outliers, no div-free |
| `decoupled` | Dual-VENC unwrap + inverse-var fusion + smoothing (no PSF deconv / div-free) | 102 / 113 | `0.0` | **6 / 6** (`F=51.81`, `T=18.45`, `J=240.3`, `S=0.411`, `O=0.095`, `C=33.23`) | **5 / 5** | High-VENC wrap, partial-volume bias, outliers, no div-free |
| `strong_baseline` | Competent generalist baseline: order-2 bg refit + 4D Laplacian high-VENC unwrap + dual-VENC fusion + temporal Fourier filter + 3D FFT Wiener deconv | 102 / 113 | `0.0` | **6 / 6** (`F=34.09`, `T=8.91`, `J=73.03`, `S=0.189`, `O=0.075`, `C=14.87`) | **5 / 5** | Periodic Wiener wall ringing, non-robust bg & L2 outlier sensitivity, no div-free |
| `strong_cg_l2` | Ultra-strong baseline: robust Huber order-2 bg + spatiotemporal dual-VENC unwrap + exact masked adjoint CG PSF deconv + div-free + temporal reg (L2 weighted, unfactorized wall) | 103 / 113 | `0.0` | **5 / 6** (`F=22.23`, `J=28.38`, `S=0.201`, `O=0.084`, `C=1.206`; passes `T=1.95 <= 2.10`) | **5 / 5** (`B_fj=4.33`, `B_tc=2.55`, `B_so=19.95`, `medS=0.278`, `medO=0.126`) | Missing no-slip boundary-layer coupling, missing robust IRLS outlier/artifact rejection, cubic residual & high-VENC wrap errors |

## 5. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `113 / 113` checks passed, `0` Harbor exceptions, verifier elapsed **`22.366 s`** (total Harbor job `37 s`, `verifier.timeout_sec = 600.0 s` = **26.8×** oracle verify time `>= 4×`), peak RSS **`119.93 MiB`** (`<= 3072 MiB`), determinism `max_abs_diff = 0.0`.
- **Harbor `nop`**: `reward.txt = 0.0`, `0` Harbor exceptions (total Harbor job `16 s`).

### Oracle Accuracy & Headroom Table (Every Continuous SLA `>= 15%` Headroom)

| Gate | Oracle | Limit | Headroom | Worst Regime (if applicable) | Status |
|---|---:|---:|---:|---|---|
| Pooled Field (mm/s) | `2.87175` | `9.04` | `+68.2%` | — | PASS |
| Pooled Transport (mL/s) | `0.66168` | `2.10` | `+68.5%` | — | PASS |
| Pooled Jet (mm/s) | `4.36252` | `20.0` | `+78.2%` | — | PASS |
| Pooled Shear (Pa) | `0.00935` | `0.01402` | `+33.3%` | — | PASS |
| **Pooled Oscillation** | **`0.00776`** | **`0.00918`** | **`+15.5%`** | — | **PASS** |
| Pooled Continuity (1/s) | `0.16407` | `0.760` | `+78.4%` | — | PASS |
| Worst `B(Field, Jet)` | `0.59316` | `1.28` | `+53.7%` | `R12_correlated_artifacts_compound_stress` | PASS |
| Worst `B(Transport, Continuity)` | `0.70812` | `1.22` | `+42.0%` | `R12_correlated_artifacts_compound_stress` | PASS |
| **Worst `B(Shear, Oscillation)`** | **`0.94081`** | **`1.23`** | **`+23.5%`** | **`R12_correlated_artifacts_compound_stress`** | **PASS** |
| Worst Median Shear (Pa) | `0.01147` | `0.0178` | `+35.5%` | `R12_correlated_artifacts_compound_stress` | PASS |
| **Worst Median Oscillation** | **`0.00952`** | **`0.0125`** | **`+23.8%`** | **`R09_low_snr_high_venc_ratio`** | **PASS** |

### Per-Regime Oracle Summary

| Regime | Field | Transport | Jet | Shear | Oscillation | Continuity | `B_fj` | `B_tc` | `B_so` | Med Shear | Med OSI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R01_baseline_eccentric_aorta` | 2.40 | 0.57 | 3.70 | 0.00927 | 0.00867 | 0.108 | 0.229 | 0.216 | 0.815 | 0.00797 | 0.00711 |
| `R02_multifold_high_jet` | 2.05 | 0.46 | 3.09 | 0.00679 | 0.00324 | 0.103 | 0.194 | 0.181 | 0.424 | 0.00665 | 0.00172 |
| `R03_heavy_partial_volume_shear` | 2.14 | 0.41 | 3.34 | 0.01160 | 0.00913 | 0.094 | 0.205 | 0.162 | 0.915 | 0.01080 | 0.00855 |
| `R04_strong_near_wall_reversal_osi` | 1.97 | 0.37 | 2.96 | 0.00884 | 0.00786 | 0.089 | 0.186 | 0.150 | 0.752 | 0.00795 | 0.00779 |
| `R05_intense_helical_dean_secondary` | 2.10 | 0.48 | 3.22 | 0.00953 | 0.00621 | 0.100 | 0.200 | 0.188 | 0.678 | 0.00918 | 0.00654 |
| `R06_strong_axial_jet_evolution` | 2.11 | 0.49 | 3.21 | 0.00701 | 0.00743 | 0.111 | 0.201 | 0.195 | 0.673 | 0.00731 | 0.00732 |
| `R07_static_tissue_motion_contamination` | 2.42 | 0.68 | 3.38 | 0.00814 | 0.00973 | 0.115 | 0.224 | 0.254 | 0.854 | 0.00724 | 0.00782 |
| `R08_cubic_timevarying_eddy_residual` | 2.32 | 0.47 | 3.89 | 0.00962 | 0.00847 | 0.117 | 0.227 | 0.193 | 0.813 | 0.00980 | 0.00731 |
| `R09_low_snr_high_venc_ratio` | 2.88 | 0.62 | 5.18 | 0.01011 | 0.01022 | 0.145 | 0.291 | 0.249 | 0.938 | 0.01025 | 0.00952 |
| `R10_transient_systolic_signal_loss` | 2.32 | 0.49 | 3.77 | 0.00891 | 0.00647 | 0.111 | 0.225 | 0.194 | 0.671 | 0.00792 | 0.00657 |
| `R11_sparse_outliers_at_good_mag` | 5.48 | 1.56 | 7.18 | 0.01012 | 0.00646 | 0.288 | 0.498 | 0.590 | 0.713 | 0.00998 | 0.00591 |
| `R12_correlated_artifacts_compound_stress` | 6.27 | 1.34 | 9.42 | 0.01222 | 0.00923 | 0.587 | 0.593 | 0.708 | 0.941 | 0.01147 | 0.00886 |

## 6. Hygiene Verification
- Manual Docker verification image `bmebench-b-bme-256-annalsofbiom-from-case-studies-to:verify` removed; zero orphaned containers remaining.
- Zero private wrong controls or scratch artifacts inside `tasks/bme-256-annalsofbiom-from-case-studies-to/`.
- Verdict: **`ready_for_c`**.
