# Role B Blind Independent Verifier Report — `bme-289-ieeejbhi-improving-medical-visual`

## 1. Blind Pre-Check & Authenticity Audit
- **Blindness**: The entire hidden verifier under `tasks/bme-289-ieeejbhi-improving-medical-visual/tests/` was designed, calibrated, and frozen strictly from the 7 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/encoder.py`, `environment/alignment.py`, `environment/smoke.py`) and `PUBLIC-HANDOFF.md` without ever reading `solution/` or any Role A authoring artifacts.
- **Public Integrity & Day-1 Anonymity**:
  - All 7 public SHA-256 digests match `PUBLIC-HANDOFF.md` verbatim.
  - Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, shared paths, or mirror references found in `instruction.md`, `task.toml`, `environment/`, or `tests/`.
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64` and preserves default `root` user with 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**:
  - Both fixed upstream modules (`MultiHeadedAttention` in `encoder.py`, `cal_cov_tool` and `attend` in `alignment.py`) are preserved verbatim before `# === extension ===` and enforced via independent SHA-256 prefix checks and isolated-process fixed readout execution.
  - `CONTRACT.md` is unambiguous across all coordinate conventions, Gaussian parameterization, site calibration protocol, fixed readouts, hard bounds, and float64 metric definitions.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), creates `/logs/verifier`, cleans temporary working directory via `trap cleanup EXIT`, enforces 575s inner timeout, guarantees valid fallback `reward.txt` (`0.0`) and `results.json` on crash/timeout.
- `tests/golden_readers.py`: Independent clean copies of the fixed `MultiHeadedAttention`, `cal_cov_tool`, `attend`, `read`, and `covariance` readers plus golden SHA-256 digests for the immutable prefixes of `encoder.py` (1467 bytes) and `alignment.py` (2631 bytes).
- `tests/candidate_worker.py`: Isolated persistent child process importing `/workspace/alignment.py` and `/workspace/encoder.py` (with `sys.stdout` redirected to `sys.stderr` and binary length-prefixed IPC over pipes, keeping `/tests` off `sys.path`). Paired test images are never transmitted until `forecast()` returns and passes validation.
- `tests/hidden_phantom.py`: Deterministic digital projection chest subtraction phantom generating **12 distinct adversarial clinical/physical acquisition regimes** (2 independent sites per regime = **24 sites total**; per site: 128 calibration pairs, 256 held-out report-only studies, 256 paired test studies; total 3,072 cal pairs + 6,144 report-only + 6,144 paired test studies). Site models apply smooth bilateral lung-differential + quadratic spatial warps with exact local Jacobian + isotropic magnification (`Sigma_det = M^2 R J Sigma_nom J^T R^T`) and smooth position-dependent attenuation calibration (`gain(x, y)`).
- `tests/run_verifier.py`: Evaluates **30 mandatory checks** across **8 structured families**:
  1. `integrity_and_anti_bypass` (3 checks): `encoder.py` & `alignment.py` prefix SHA-256 integrity + isolated worker boot.
  2. `contract_invariants_and_resources` (14 checks): all 12 regimes (24 sites) finite/shape/range invariants (`proxy in [0, 0.8]`, `mass in [0, 30]`, `F in [0, 0.35]`, `p in [0, 1.00001]`, `max|p - sum(M)| <= 1e-5`), combined RSS `VmHWM <= 3072 MiB`, inner runtime `<= 575s`.
  3. `determinism_and_statelessness` (1 check): Site 0 replayed on the same reused worker interpreter after all 24 sites (`max_abs_diff <= 1e-5` across `pred_cov`, `M`, `F`, `p`).
  4. `report_only_covariance` (2 checks): `Covariance` pooled `<= 0.315`, max regime `<= 0.345`.
  5. `support_calibration_miss_false` (4 checks): `Miss` pooled `<= 0.265` / max `<= 0.335`; `False` pooled `<= 0.388` / max `<= 0.490`.
  6. `quantitative_field_attenuation` (2 checks): `Field` pooled `<= 0.460`, max regime `<= 0.540`.
  7. `spatial_grounding_localization` (2 checks): `Spatial` pooled `<= 0.195`, max regime `<= 0.236`.
  8. `conditional_contrast_shape` (2 checks): `Contrast` pooled `<= 0.395`, max regime `<= 0.480`.

### 12 Adversarial Clinical/Physical Acquisition Regimes
| Regime | Primary Stress Factor |
| --- | --- |
| `R01_baseline_clinical` | Moderate bilateral affine warp, mild attenuation gradient, baseline noise/nuisances |
| `R02_bilateral_lung_warp` | Strong opposing left/right lung misregistration + quadratic warp curvature |
| `R03_heel_attenuation_mag` | Strong anode heel/bilateral attenuation gradient + magnification spread |
| `R04_heavy_subtraction_bias` | Strong positive & negative low-frequency nonuniform subtraction bias |
| `R05_residual_ribs_anatomy` | Prominent opposing-tilt rib cage residuals, mediastinum, diaphragm, cardiac silhouette |
| `R06_devices_tubes_leads` | High rate of sharp ECG leads, thin wires/tubes, apical clips (added & removed) |
| `R07_unreported_distractors` | High rate of unreported opacities including near-miss distractors near absent rows |
| `R08_crowded_same_lung` | Tighter intra-lung separation (6.6+ px) testing sentence identity & overlap separation |
| `R09_band_anisotropy_angle` | 80% elongated band opacities with ±π angle wrap and larger angle/width jitter |
| `R10_high_noise_low_snr` | Elevated correlated quantum mottle noise + lower peak contrast |
| `R11_large_obs_jitter` | Large paired-test centre/width/angle/peak observation deviations |
| `R12_combined_adverse` | Simultaneous bilateral warp, attenuation gradient, bias, ribs, devices, distractors, noise |

## 3. Discrimination Control Matrix (`5/5` Independent Wrong Controls Score `0.0`)
Control scripts are kept privately in `authoring/bme-289-ieeejbhi-improving-medical-visual/b-controls/` and executed against the frozen `/tests/test.sh` inside the clean task image (`--cpus=2`, 2-thread caps):

| Control | Description | Reward | Pass/Total | Cov (P / Max) | Miss (P / Max) | False (P / Max) | Field (P / Max) | Spatial (P / Max) | Contrast (P / Max) | Failing Families |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| `c1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 5/18 | — | — | — | — | — | — | Contract + all 5 metric families |
| `c2_standalone_bypass` | Alters fixed reader prefixes to bypass upstream modules | **0.0** | 0/2 | — | — | — | — | — | — | `integrity_and_anti_bypass` |
| `c3_decoupled_static` | Valid prefixes; nominal coordinates, static `p=0.75`, no calibration/refinement | **0.0** | 20/30 | 1.153 / 1.447 | 0.250 / 0.250 | 0.750 / 0.750 | 0.989 / 1.077 | 0.624 / 0.665 | 1.036 / 1.149 | 5 metric families (10/12 metric checks) |
| `c4_strong_competent_baseline` | Global affine calibration + linear plane bg + local matched-filter localization & SNR support | **0.0** | 23/30 | **0.551 / 0.834** | 0.104 / 0.199 | **0.469 / 0.599** | 0.432 / **0.583** | 0.193 / **0.257** | 0.378 / **0.501** | **5 distinct metric families** (Cov P/M, False P/M, Field M, Spatial M, Contrast M) |
| `c5_bilateral_independent_baseline` | Per-lung affine warp + linear gain + 2D quadratic bg + independent local matched-filter | **0.0** | 24/30 | **0.620 / 1.154** | 0.135 / 0.268 | 0.344 / **0.498** | 0.418 / **0.558** | 0.193 / **0.273** | 0.375 / **0.498** | **5 distinct metric families** (Cov P/M, False M, Field M, Spatial M, Contrast M) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `30/30` mandatory checks passed, `0` Harbor exceptions, inner `oracle_verify_sec = 51.713s` (`verifier.timeout_sec = 600.0s` = **11.6× >= 4×**), combined peak memory `2053.68 MiB <= 3072 MiB` (worker peak `809.59 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `5/18` checks passed, `0` Harbor exceptions, `elapsed_sec = 1.522s`.

### Oracle vs Thresholds & Headroom Table
| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Max-Regime Oracle | Worst Regime | Max-Regime Limit | Max-Regime Headroom |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `Covariance` | `0.24720` | `0.315` | **+21.5%** | `0.26800` | `R03_heel_attenuation_mag` | `0.345` | **+22.3%** |
| `Miss` | `0.19183` | `0.265` | **+27.6%** | `0.26597` | `R08_crowded_same_lung` | `0.335` | **+20.6%** |
| `False` | `0.22618` | `0.388` | **+41.7%** | `0.32285` | `R10_high_noise_low_snr` | `0.490` | **+34.1%** |
| `Field` | `0.30142` | `0.460` | **+34.5%** | `0.36902` | `R12_combined_adverse` | `0.540` | **+31.7%** |
| `Spatial` | `0.11276` | `0.195` | **+42.2%** | `0.15307` | `R12_combined_adverse` | `0.236` | **+35.1%** |
| `Contrast` | `0.24027` | `0.395` | **+39.2%** | `0.32725` | `R12_combined_adverse` | `0.480` | **+31.8%** |

Every continuous SLA meets `>= 15%` fair oracle headroom (minimum headroom `+20.6%`, binding `Covariance` at `+21.5% / +22.3%`), while all five wrong controls — including two genuinely strong competent baselines — fail `0.0` across 5 distinct metric families.

## 5. Verdict
**`ready_for_c`** — Task passes all blind authenticity, anonymity, discrimination, resource/timeout, and native Harbor 0.28.0 double-baseline requirements.
