# Role B Blind Independent Verification Report — `bme-158-miccai-digs-dynamic-cbct-reconstru`

## 1. Blind Pre-Check & Real-BME-Systems Audit
- **Strict Blind Independence**: Designed, implemented, and froze `tests/phantom_gen.py`, `tests/verify_suite.py`, and `tests/test.sh` strictly from `instruction.md`, `task.toml`, and `environment/**` (`CONTRACT.md`, `cbct4d/`, `cuda_ext/`, `smoke_data/`) before ever reading `solution/solve.sh`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**` — zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames/hostnames/internal paths/mirror URLs.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default root user intact for Harbor 0.28.0, and builds the real CUDA C++ extension `xray_gaussian_rasterization_voxelization` (`GaussianRasterizer`, `GaussianVoxelizer`).
- **Real-BME-Systems Authenticity**: Verified authentic GPU-accelerated 4D dynamic Cone-Beam CT reconstruction operating directly through the installed CUDA X-ray Gaussian rasterization/voxelization extension and `cbct4d` package (`FFD`, `GaussianModel`, `render`, `query`, cone-beam `Camera` with per-view half-fan `offDetector`). No toy puzzle or generic ML regression fallback.

---

## 2. Independent Adversarial Hidden Verifier Architecture (`tests/`)
- `tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint; sets `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `TMPDIR` cleanup via `trap cleanup EXIT`, invokes `/tests/verify_suite.py`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 18/18 mandatory checks pass, else `0.0`).
- `tests/phantom_gen.py`: Self-contained GPU-accelerated analytical 3D+t thoracic/upper-abdominal CBCT phantom generator (`ThoracicAnatomy` + `ContinuousDeformationField` + exact `Camera`-matched cone-beam ray marching + realistic Beer-Lambert quantum Poisson/electronic noise + sparse dead/hot pixels & single-pixel readout stripes). Generates 12 distinct non-stationary clinical dynamic CBCT regimes strictly adhering to `CONTRACT.md` (anatomy confined smoothly inside the observable cone-beam axial frustum `|z| <= 0.78`, exact zero-temporal-mean gauge over training timestamps, strictly diffeomorphic ground truth $\det \mathbf{K}^{\text{gt}} \in [0.55, 1.68]$, excursions up to ~22 mm, 1–2 moving pulmonary nodules/tumors, and 6 unseen held-out views/timestamps per regime).
- `tests/verify_suite.py`: Freshly generates hidden scans in an isolated temporary directory, runs the candidate CLI via isolated subprocess (`runpy.run_module("cbct4d.reconstruct", run_name="__main__")` with clean CUDA sync & `os._exit(rc)` to avoid a PyTorch 2.14.1+cu130 ARM64 C++ static-destructor `SIGABRT` race after `main()` returns), independently renders all 4D volumes via `GaussianVoxelizer` ($\boldsymbol{\Sigma}_t = \mathbf{K}\boldsymbol{\Sigma}_0\mathbf{K}^T$) and held-out projections via `GaussianRasterizer` (`deformJacobians=K`), and verifies **18 mandatory cases across 9 hidden families**:

| Family | Cases | Coverage |
|---|---:|---|
| `ffd_and_integration` | 3 | Exact 64-pt cubic B-spline vs independent `float64` reference (iso, anisotropic shifted `off_origin`, multi-channel `C=10`), linear reproduction, boundary zero-derivative clamping, analytical Jacobian vs central FD, CUDA autograd (`ctrl_grid` & `points`), and `GaussianModel` + `render` + `query` CUDA integration |
| `irregular_respiratory` | 2 | `R01_amp_mod_drift` (amplitude modulation + baseline drift), `R02_hysteresis_out_of_phase` (out-of-phase SI/AP hysteresis, 2 tumors) |
| `transients_and_multimode` | 2 | `R03_deep_inhale_transient` (non-periodic deep inhale/exhale surge, ~21–22 mm excursion), `R04_cardiac_respiratory_3mode` (3 independent modes: respiratory + bilateral + higher-frequency cardiac) |
| `biomech_shear_compression` | 2 | `R05_strong_lung_compression` (strong anisotropic volumetric lung compression/expansion), `R06_diaphragm_shear_sliding` (strong AP diaphragm/spine shear sliding) |
| `geometry_halffan_shortscan` | 2 | `R07_displaced_halffan` (displaced half-fan detector `off_u = +35%` + `off_v` jitter), `R08_shortscan_limited_arc` (`240°` short-scan limited arc) |
| `sparse_nonuniform_acquisition` | 2 | `R09_sparse_42views` (42 sparse views over `360°`), `R10_nonuniform_timestamps_halffan` (non-uniform timestamps + displaced half-fan `-30%`) |
| `lowdose_defective_detector` | 2 | `R11_lowdose_quantum_noise` (heavy low-dose Poisson $I_0=7000$ + electronic noise + 1.5% dead/hot pixels), `R12_defective_stripes_combined` (low-dose + defective pixels + 2 single-pixel readout stripes + half-fan + non-uniform timestamps + transient) |
| `pooled_clinical_sla` | 1 | Dual-lock pooled 12-regime mean gate across all 6 quantitative BME metrics |
| `anti_bypass_determinism_resources` | 2 | Permutation-invariant physical determinism + boundary/single-point/unsorted/OOB query edge cases; global `cbct4d.ffd.FFD.forward` anti-bypass instrumentation audit + memory budget (`<= 3.0 GiB` total, `<= 2.0 GiB` VRAM) |

---

## 3. Independent Wrong-Control Discrimination Matrix
All 4 private wrong controls (stored under `authoring/bme-158-miccai-digs-dynamic-cbct-reconstru/b-controls/`) were evaluated against the exact frozen `tests/` suite:

| Control | Description | Pass / Total | Reward | Failed Families | Key Failure Modes |
|---|---|---:|---:|---|---|
| **Control 1: `nop`** | Untouched starter workspace (`NotImplementedError`) | 0 / 18 | **0.0** | All 9 / 9 families | Raises `NotImplementedError` on `FFD` and `reconstruct_scan` |
| **Control 2: `standalone-bypass`** | Valid `FFD`, but `evaluate_deformation` uses a disconnected analytical stub bypassing `cbct4d.ffd.FFD` | 3 / 18 | **0.0** | 8 / 9 families | Caught by `FFD.forward` anti-bypass instrumentation (`ffd_calls=0`) on all 12 regimes + fails all accuracy SLAs |
| **Control 3: `static-decoupled`** | Valid `FFD` + real CUDA `GaussianModel` / `GaussianRasterizer` 3D static reconstruction (zero motion) | 5 / 18 | **0.0** | 7 / 9 families | Passes FFD/integration, determinism, anti-bypass/memory; fails all 12 dynamic regimes & all 6 pooled SLAs (`vol_rmse_e3=4.20`, `moving_dssim=0.608`, `proj=9.01%`, `epe=4.52mm`, `tre=6.45mm`, `jac_det_mae=0.0708`) |
| **Control 4: `strong-competent-baseline`** | Bug-free FBP-seeded full 4D dynamic Gaussian Splatting on CUDA (`FFD` + `TemporalBSpline` + `GaussianRasterizer` + `deformJacobians`, single-mode rank-1 + L2 loss + smoothness reg) | 12 / 18 | **0.0** | 5 / 9 families (`biomech_shear_compression`, `geometry_halffan_shortscan`, `sparse_nonuniform_acquisition`, `lowdose_defective_detector`, `pooled_clinical_sla`) | Fails 5 individual hard regimes (`R05`, `R07`, `R10`, `R11`, `R12`), violates diffeomorphic safety bounds on `R07` (`min_jac_det=0.2437 < 0.30`, `max_jac_det=3.8019 > 2.50`), and fails ALL 6 pooled clinical SLAs (`vol_rmse_e3=2.35`, `moving_dssim=0.324`, `proj=3.06%`, `epe=3.18mm`, `tre=4.43mm`, `jac_det_mae=0.0781`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Oracle Headroom

Executed via native `harbor run -e docker`:
- **Harbor `oracle`**: `reward.txt = 1.0`, `18/18` passed, **0 Harbor exceptions**, verifier runtime **`204.96 s`** (`4.39×` headroom under `verifier.timeout_sec = 900.0 s`), peak subprocess RSS `2.177 GiB`, eval peak GPU VRAM `0.567 GiB` (total est. `2.744 GiB <= 3.0 GiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0/18` passed, **0 Harbor exceptions**, verifier runtime `45.84 s`.

### Quantitative Oracle vs Strong-Baseline vs Contract Thresholds

| Metric | Oracle Pooled Mean | Pooled Threshold | Pooled Headroom | Oracle Worst Regime | Worst-Case Ceiling | Worst-Case Headroom | Strong Baseline Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vol_rmse_e3` ($10^{-3}\,\text{mm}^{-1}$, ↓) | **1.4969** | $\le 2.1200$ | **+29.4%** | **1.7454** (`R07`) | $\le 2.8500$ | **+38.8%** | 2.3526 (FAIL) |
| `moving_dssim` ($1-\text{SSIM}$, ↓) | **0.1603** | $\le 0.2380$ | **+32.7%** | **0.2000** (`R12`) | $\le 0.3100$ | **+35.5%** | 0.3242 (FAIL) |
| `heldout_proj_nrmse_pct` (%, ↓) | **1.4976%** | $\le 2.3800\%$ | **+37.1%** | **1.8384%** (`R01`) | $\le 3.3800\%$ | **+45.6%** | 3.0599% (FAIL) |
| `dvf_epe_mm` (mm, ↓) | **1.8687** | $\le 2.6500$ | **+29.5%** | **2.7267** (`R05`) | $\le 4.0500$ | **+32.7%** | 3.1826 (FAIL) |
| `tumor_tre_mm` (mm, ↓) | **2.3020** | $\le 3.7800$ | **+39.1%** | **3.3473** (`R05`) | $\le 7.2000$ | **+53.5%** | 4.4278 (FAIL) |
| `jac_det_mae` (↓) | **0.0427** | $\le 0.0600$ | **+28.8%** | **0.0619** (`R05`) | $\le 0.0840$ | **+26.3%** | 0.0781 (FAIL) |
| `min_jac_det` / `max_jac_det` | — | — | — | **[0.70, 1.36]** (0% folded) | $[0.30, 2.50]$ | safe | [0.24, 3.80] (FAIL) |

### Per-Regime Oracle Breakdown (Harbor Run)

| Regime | CLI (s) | `vol_rmse_e3` | `moving_dssim` | `proj_nrmse` | `dvf_epe_mm` | `tumor_tre_mm` | `jac_det_mae` | `det(K)` Range |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R01_amp_mod_drift` | 16.1 | 1.420 | 0.148 | 1.84% | 2.26 | 3.00 | 0.0432 | [0.78, 1.21] |
| `R02_hysteresis_out_of_phase` | 8.0 | 1.577 | 0.160 | 1.75% | 1.98 | 2.42 | 0.0434 | [0.78, 1.31] |
| `R03_deep_inhale_transient` | 12.2 | 1.418 | 0.127 | 1.30% | 1.00 | 0.77 | 0.0307 | [0.70, 1.25] |
| `R04_cardiac_respiratory_3mode` | 12.3 | 1.392 | 0.147 | 1.37% | 1.69 | 2.66 | 0.0450 | [0.81, 1.23] |
| `R05_strong_lung_compression` | 6.7 | 1.537 | 0.177 | 1.53% | 2.73 | 3.35 | 0.0619 | [0.83, 1.36] |
| `R06_diaphragm_shear_sliding` | 14.7 | 1.500 | 0.151 | 1.63% | 1.91 | 2.07 | 0.0459 | [0.76, 1.31] |
| `R07_displaced_halffan` | 13.3 | 1.745 | 0.194 | 1.35% | 2.23 | 3.03 | 0.0449 | [0.85, 1.26] |
| `R08_shortscan_limited_arc` | 13.0 | 1.244 | 0.123 | 1.13% | 0.83 | 0.46 | 0.0232 | [0.78, 1.29] |
| `R09_sparse_42views` | 11.7 | 1.395 | 0.144 | 1.28% | 1.47 | 1.76 | 0.0359 | [0.75, 1.24] |
| `R10_nonuniform_timestamps_halffan` | 15.9 | 1.667 | 0.183 | 1.45% | 2.20 | 2.91 | 0.0534 | [0.89, 1.22] |
| `R11_lowdose_quantum_noise` | 9.1 | 1.495 | 0.168 | 1.69% | 1.85 | 2.37 | 0.0425 | [0.81, 1.26] |
| `R12_defective_stripes_combined` | 9.0 | 1.573 | 0.200 | 1.66% | 2.26 | 2.81 | 0.0425 | [0.81, 1.20] |

---

## 5. Docker Hygiene & Verdict
- Temporary verification image `bmebench-b-bme-158-miccai-digs-dynamic-cbct-reconstru:verify` removed via `docker rmi -f`.
- All wrong-control scripts and logs kept strictly under `authoring/bme-158-miccai-digs-dynamic-cbct-reconstru/b-controls/` (never inside `tasks/`).
- **Verdict**: **`ready_for_c`** — independent verifier passes Harbor `oracle=1.0`, fails Harbor `nop=0.0`, rejects all 4 independent wrong controls (including a genuinely dynamic rank-1 4D-GS baseline failing 5/9 families and all 6 pooled SLAs), and maintains 26%–53% fair oracle headroom across every quantitative SLA with 4.39× timeout headroom.
