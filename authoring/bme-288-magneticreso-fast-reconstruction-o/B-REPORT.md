# Role B Blind Independent Grader & Verifier Report — `bme-288-magneticreso-fast-reconstruction-o`

## 1. Pre-Check & Blind Independence Audit
- **Strict Blind Independence**: Designed, implemented, and calibrated the complete hidden verifier (`tests/workloads.py`, `tests/verify_suite.py`, `tests/test.sh`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` or any Role A test code.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 9 public files match `PUBLIC-HANDOFF.md` SHA-256 hashes byte-for-byte with zero paper title/author/venue/DOI/arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirrors.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64` (authorized `bmebench-base-*:arm64` image), preserves default root user, and pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed authentic multicoil gradient-echo MRI motion + off-resonance B0 local k-space kernel calibration integrated directly with `/workspace/engine.py` (`geometry`, `grid_data`, `KernelBank`, `conjugate_gradient`, `reconstruct`), `/workspace/datasets.py` (`Calibration.pairs`, `Calibration.estimate`), and `/workspace/worker.py`.
- **Contract Consistency**: All array shapes, dtypes, coordinate frames, FFT conventions, duplicate-tap noise gain definitions, field mask (`|X| > 0.08`), gradient operator `D`, 12-regime aggregation (`10×3 + 2×6 = 42` scans), and 65 SLA inequalities (`5` pooled + `60` regime) in `CONTRACT.md` are mathematically consistent and unambiguous.

## 2. Independent Hidden Verifier Design (`tasks/bme-288-magneticreso-fast-reconstruction-o/tests/`)
- **`test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), creates `/logs/verifier`, pins CPU threads to `2`, cleans up temporary exchange directories via `trap cleanup EXIT`, catches non-zero exits cleanly, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
- **`workloads.py`**: Deterministic fixed-seed physics simulator generating **12 distinct adversarial clinical/physical regimes** (`10 × 3 + 2 × 6 = 42` scans, `N=32`, `L=20`, `C=8`, `J=5`, `E=5`) strictly honoring every contract precondition (`reference`/`moving` unit sum-of-squares, `times` strictly increasing and 4-of-5 alias-free on `±65 Hz`, `|F| <= 65 Hz`, double-precision unrounded `k` forward synthesis prior to float32 `engine.geometry` export, 4× supersampled partial-volume complex anatomy, low-resolution contrast/gain/phase-perturbed `scout`, full-span R=2 variable-density permuted phase-encode trajectories):
  1. `R01_nominal_motion_b0` (3 scans): Moderate rigid motion, smooth B0 drift, mild navigator noise/outliers.
  2. `R02_long_echo_offres` (3 scans): Long echo times (`te = 0.037 s`) with large global + spatial B0 shifts.
  3. `R03_large_abrupt_motion` (3 scans): Uncorrelated abrupt shot-to-shot rotation/translation and B0 jumps (defeats temporal smoothing).
  4. `R04_continuous_breathing` (3 scans): Coupled continuous respiratory pose and strong breathing-like B0 drift.
  5. `R05_local_susceptibility` (3 scans): Strong localized Gaussian susceptibility pockets on top of quadratic background.
  6. `R06_nav_phase_outliers` (3 scans): Heavy sparse echo-specific full-circle `[-pi, pi]` navigator phase contamination (`22%` active pixels).
  7. `R07_nav_dropout_patches` (3 scans): High navigator dropout (`16%` random + contiguous `2×2` patches of exact zeros).
  8. `R08_low_snr_noise_stress` (3 scans): High imaging receiver noise `sigma` and noisy navigators stressing noise-gain vs fidelity trade-off.
  9. `R09_fine_anatomy_detail` (3 scans): High-detail anatomical phantom with fine cortical striations and small focal lesions.
  10. `R10_coil_and_traj_shift` (3 scans): Asymmetric sharp-gradient 8-channel coil profiles, concentric ring anatomy, and asymmetric permuted trajectories.
  11. `R11_compound_abrupt_long_te` (6 scans): Compound abrupt motion + long `te` + susceptibility + phase outliers + dropout + fine anatomy.
  12. `R12_compound_drift_snr_detail` (6 scans): Compound breathing drift + lower SNR + sharp coils + asymmetric trajectory + corrupted/dropped navigators.
- **`verify_suite.py`** (111 total graded checks):
  - **Integrity & Anti-Bypass (3 checks)**: SHA-256 verification of `/workspace/engine.py` and `/workspace/worker.py`; isolated subprocess probe verifying `grogify.calibrate` genuinely calls `datasets.Calibration.estimate` and returns a finite nonzero field; repeat-scan check at the end of the persistent worker session proving exact determinism (`<= 1e-10`) and zero cross-scan state leakage.
  - **Resource Budget (1 check)**: Peak RSS (`worker VmHWM + verifier VmHWM <= 3072 MiB`).
  - **Per-Scan Physical & Output Bounds (42 checks)**: Exact shapes/dtypes, finiteness, `|field| <= 100`, `|bank| <= 5`, and duplicate-tap-collapsed local noise gain `sqrt(v[i, l]) <= 4.0` on every sample `(i, l)`.
  - **Regime SLAs (60 checks)** and **Pooled SLAs (5 checks)**: Exact `CONTRACT.md` ceilings enforced with inclusive upper bounds and no rounding.

## 3. Independent Wrong-Control Discrimination Matrix
All five wrong controls (stored privately in `authoring/bme-288-magneticreso-fast-reconstruction-o/b-controls/`) were evaluated against the exact frozen `/tests/test.sh` inside Docker (`--cpus=2`, 2 threads):

| Control | Description | Reward | Pass / Total | Pooled Field (`<=0.503`) | Pooled MC (`<=0.108`) | Pooled Img (`<=0.096`) | Pooled Det (`<=0.237`) | Pooled NG (`<=1.130`) | Elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `2 / 70` | n/a | n/a | n/a | n/a | n/a | `0.65 s` |
| `ctrl2_standalone_bypass` | Bypasses `datasets.Calibration.estimate`; identity center-tap bank | `0.0` | `58 / 111` | `19.1425` (FAIL) | `1.4658` (FAIL) | `1.3143` (FAIL) | `1.4074` (FAIL) | `1.0000` (PASS) | `7.14 s` |
| `ctrl3_decoupled_no_b0` | Coherent scout kernel with zero B0 field (`field=0`) | `0.0` | `58 / 111` | `19.1425` (FAIL) | `1.4666` (FAIL) | `1.3174` (FAIL) | `1.4085` (FAIL) | `0.9088` (PASS) | `36.31 s` |
| `ctrl4_strong_competent` | Bug-free 4-of-5 robust B0 + IRLS exact-grid sparse biharmonic interp + duplicate-tap diagonal `\|scout\|^2` Tikhonov kernel | `0.0` | `81 / 111` | `1.2213` (FAIL) | `0.1536` (FAIL) | `0.1118` (FAIL) | `0.1829` (PASS) | `1.2493` (FAIL) | `60.77 s` |
| `ctrl5_coherent_naive_b0` | Coherent scout kernel + standard non-outlier-robust matched-filter B0 | `0.0` | `66 / 111` | `2.7707` (FAIL) | `0.3140` (FAIL) | `0.2493` (FAIL) | `0.3325` (FAIL) | `1.1813` (FAIL) | `73.56 s` |

- `ctrl2_standalone_bypass` fails the `antibypass_calibration_path` integrity probe in addition to 4/5 pooled and 48/60 regime SLAs.
- `ctrl4_strong_competent` passes all integrity, determinism, memory, per-scan physical bounds, and `detail`, yet decisively fails **4/5 pooled axes** (`field`, `multicoil`, `image`, `noise_gain`) and **26/60 regime SLAs** across all 12 regimes.
- `ctrl5_coherent_naive_b0` fails **5/5 pooled axes** and **40/60 regime SLAs**, confirming both coupled subsystems (robust exact-grid B0 estimation and scout-aware local kernel calibration) are jointly necessary.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `111 / 111` checks passed, `0` exceptions, `oracle_verify_sec = 51.899 s` (`11.6×` safety margin below `verifier.timeout_sec = 600.0 s`), peak memory `606.95 MiB` (`48.38 MiB` worker + `558.57 MiB` verifier <= `3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `2 / 70` checks passed, `0` exceptions, `0.409 s` verify time.

### Oracle Pooled & Worst-Regime Headroom Table
| Axis | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Field (Hz) | `0.38351` | `0.503` | **`23.76%`** | `0.45706` (`R08_low_snr_noise_stress`) | `0.630` | **`27.45%`** |
| Multicoil | `0.08368` | `0.108` | **`22.52%`** | `0.10143` (`R02_long_echo_offres`) | `0.131` | **`22.58%`** |
| Image | `0.06596` | `0.096` | **`31.29%`** | `0.07929` (`R02_long_echo_offres`) | `0.128` | **`38.06%`** |
| Detail | `0.13558` | `0.237` | **`42.79%`** | `0.16037` (`R07_nav_dropout_patches`) | `0.328` | **`51.11%`** |
| Noise gain | `0.85740` | `1.130` | **`24.12%`** | `0.99011` (`R03_large_abrupt_motion`) | `1.530` | **`35.29%`** |

### Oracle Per-Regime Breakdown (12 Regimes, 42 Scans)
| Regime | Scans | Field (Hz) | Multicoil | Image | Detail | Noise gain |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_motion_b0` | 3 | 0.3523 | 0.0620 | 0.0519 | 0.1149 | 0.7921 |
| `R02_long_echo_offres` | 3 | 0.3730 | 0.1014 | 0.0793 | 0.1349 | 0.8999 |
| `R03_large_abrupt_motion` | 3 | 0.3700 | 0.0853 | 0.0670 | 0.1482 | 0.9901 |
| `R04_continuous_breathing` | 3 | 0.3608 | 0.0833 | 0.0696 | 0.1507 | 0.8643 |
| `R05_local_susceptibility` | 3 | 0.3375 | 0.0769 | 0.0603 | 0.1239 | 0.8490 |
| `R06_nav_phase_outliers` | 3 | 0.4151 | 0.0848 | 0.0627 | 0.1234 | 0.8606 |
| `R07_nav_dropout_patches` | 3 | 0.4516 | 0.0971 | 0.0785 | 0.1604 | 0.9179 |
| `R08_low_snr_noise_stress` | 3 | 0.4571 | 0.0887 | 0.0703 | 0.1494 | 0.7381 |
| `R09_fine_anatomy_detail` | 3 | 0.3510 | 0.0695 | 0.0512 | 0.1043 | 0.7955 |
| `R10_coil_and_traj_shift` | 3 | 0.3317 | 0.0798 | 0.0637 | 0.1372 | 0.8963 |
| `R11_compound_abrupt_long_te` | 6 | 0.4078 | 0.0916 | 0.0708 | 0.1423 | 0.8838 |
| `R12_compound_drift_snr_detail` | 6 | 0.3943 | 0.0838 | 0.0664 | 0.1375 | 0.8012 |

## 5. Hygiene & Verdict
- Temporary verification Docker image `bmebench-b-bme-288-magneticreso-fast-reconstruction-o:verify` removed; zero orphaned containers remain.
- `tasks/bme-288-magneticreso-fast-reconstruction-o/tests/` contains only `test.sh`, `verify_suite.py`, and `workloads.py` (plain text, zero archives, zero `__pycache__`, zero leaks).
- Verdict: **`ready_for_c`**.
