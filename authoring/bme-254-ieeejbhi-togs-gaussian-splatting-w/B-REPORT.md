# Role B Blind Independent Verification Report — `bme-254-ieeejbhi-togs-gaussian-splatting-w`

## 1. Pre-Check & Real-BME-Systems Audit
- **Day-1 Anonymity & Provenance Audit**: Inspected `instruction.md`, `task.toml`, `PUBLIC-HANDOFF.md`, and all files under `environment/` (`CONTRACT.md`, `Dockerfile`, `driver.py`, `smoke.py`, `gaussian_renderer/__init__.py`, `scene/gaussian_model.py`, `utils/general_utils.py`, `LICENSE.md`). Zero leaks of target paper title, authors, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. Standard Inria 3D Gaussian Splatting base license/attribution retained as required.
- **Container & Harbor Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and snapshots untouched reference APIs into `/opt/reference_api`. `task.toml` allocates `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Verified authentic biomedical systems task directly extending upstream 3D Gaussian Splatting (`GaussianModel`, `gaussian_renderer.project`, `gaussian_renderer.opacity_at`, `utils.general_utils`) for 4D sparse-view rotational digital subtraction angiography (DSA) reconstruction with coupled temporal opacity dynamics, branch width calibration, detector motion registration, and nuisance rejection.
- **Contract Clarity**: `CONTRACT.md` specifies exact array schemas, inclusive bounds, camera projection/compositing physics, 14-view held-out grading trajectory, exact 6-metric formulas, and all pooled and per-regime limits (including `F >= 18` vs `F < 18` geometric caps) without ambiguity.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Designed and implemented strictly from `CONTRACT.md` without reading `solution/`:
- `render_core.cpp`: Independent float64 C++ forward rasterizer implementing exact input-order alpha compositing (`1 - prod(1 - alpha_i * exp(-q/2))` for `q <= 25`), verified to `< 1.12e-16` max absolute difference against a dense pure-Python reference loop. Compiled into an ephemeral temp directory in `test.sh` with `trap cleanup EXIT`.
- `phantom_gen.py`: Independent 3D cerebral vascular tree generator (`B=14` segments, `L=12` primitives per segment, `N=168`, `K=10`, `H=60`, `F in [15, 20]`) using 3-feeder cubic Bezier arterial trees with coincident bifurcation/trifurcation junction primitives, randomized 3D anatomical tilt, non-unit quaternions in 4 regimes, thin distal/perforator branches (`scale[:,1] < 0.75 mm`), mixed smooth hemodynamic pulse shapes across branches (~21% log-normal + ~79% varied skewed bells) with proximal-to-distal transit delay, dispersion, late venous return, and focal segmental attenuation, plus rotational C-arm trajectories, smooth polynomial+Gaussian residual subtraction backgrounds, horizontal/vertical/oblique signed line artifacts, frame-dependent heteroscedastic noise, and smooth drift + abrupt multi-frame detector jumps.
- `worker.py` & `verifier.py`: Single isolated Python 3 worker importing `/workspace` once, redirecting OS-level FD 1 stdout to detect any candidate stdout violation (0 bytes allowed), verifying input array immutability, exact `(P, R, D)` shapes/dtypes/finiteness/inclusive bounds, reference API fidelity against `/opt/reference_api`, call-chain anti-bypass spy (`project`, `prepare`, `fit` all invoked), blank-frame smoke probe, end-of-suite determinism & zero cross-study leakage repeat probe (`max_diff <= 1e-9`), and peak RSS `<= 3072 MiB`.
- `test.sh`: Compiles `render_core.cpp`, runs `verifier.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff all `86/86` mandatory checks pass, else `0.0`), and cleans up temporary files.

### Hidden Families (15 Families, 86 Mandatory Checks across 120 Independent Studies + Probes)
1. `integrity_and_api` (5 checks): `required_files_modified`, `protected_files_unchanged`, `worker_import_clean`, `reference_api_operational`, `call_chain_anti_bypass`.
2. `protocol_smoke_determinism` (3 checks): `blank_smoke_probe`, `determinism_and_no_cross_study_leak`, `memory_and_stdout_budget`.
3. 12 Adversarial Clinical/Physical DSA Regimes (10 studies each = 120 studies, 6 checks per regime = 72 checks):
   - `R01_nominal_dsa` (`F=20`)
   - `R02_limited_arc` (`F=18`)
   - `R03_high_noise` (`F=20`)
   - `R04_heavy_residual_background` (`F=19`)
   - `R05_abrupt_detector_motion` (`F=18`)
   - `R06_narrow_rapid_bolus` (`F=19`)
   - `R07_wide_vessel_heterogeneity` (`F=18`)
   - `R08_sparse_views_15` (`F=15`, short-scan geometric limits)
   - `R09_dense_overlapping_junctions` (`F=19`)
   - `R10_strong_line_artifacts` (`F=19`)
   - `R11_heterogeneous_transit_attenuation` (`F=20`)
   - `R12_sparse_views_17_combined_stress` (`F=17`, short-scan geometric limits)
4. `pooled_sla` (6 checks): Arithmetic mean of all 12 regime scores on all 6 metrics.

## 3. Wrong-Control Discrimination Matrix (`b-controls/`)

| Control | Description | Reward | Checks Passed | Pooled Failures | Regimes Failed | Runtime | Peak RSS |
|---|---|---:|---:|---|---|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `4 / 8` | Aborted at smoke | `12 / 12` (incomplete) | 0.22 s | 26.5 MiB |
| `ctrl2_bypass` | Standalone `driver.py` bypass returning zero/nominal arrays without editing required modules | `0.0` | `18 / 86` | 5/6 (`view`, `thin`, `diff`, `width`, `shift`) + 3 integrity gates | `12 / 12` | 4.09 s | 29.8 MiB |
| `ctrl3_decoupled` | Valid API, fixed `R=1`, `D=0`, naive L2 center-pixel ridge regression for `P` | `0.0` | `8 / 86` | 6/6 (`view`, `thin`, `diff`, `width`, `shift`, `spurious`) | `12 / 12` | 3.33 s | 31.5 MiB |
| `ctrl4_strong_baseline` | Full joint nonlinear solver: exact C++ adjoint + 9×9 bilinear bg + pseudo-Huber continuation + spatial/temporal Tikhonov + L-BFGS-B (no hemodynamic transit prior) | `0.0` | `57 / 86` | 4/6 (`view` 0.04236, `thin` 0.11488, `diff` 0.31932, `spurious` 0.00940) | `12 / 12` (`>=2` axes each; 3 on `R12`) | 54.12 s | 79.0 MiB |

Notice `ctrl4_strong_baseline` is a genuinely competent joint nonlinear solver (it passes `width_err = 0.02608 <= 0.0375` with +30.4% headroom and `shift_err = 0.05133 <= 0.0605` with +15.2% headroom), yet fails 4/6 pooled axes and 12/12 regimes because Tikhonov smoothness alone cannot resolve sparse-view temporal ambiguity without coupled hemodynamic bolus transit modeling.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed offline via native `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `0` Harbor exceptions, `86 / 86` checks passed, verifier runtime `27.013 s` (`verifier.timeout_sec = 600.0 s` = **22.2×** oracle verify time), peak RSS `79.61 MiB` (`<= 3072 MiB`), `stdout_bytes = 0`.
- **`nop`**: `reward.txt = 0.0`, `0` Harbor exceptions, `4 / 8` checks passed, verifier runtime `0.114 s`, peak RSS `26.48 MiB`.

### Pooled Continuous SLA Headroom (Oracle vs Strong Baseline vs Limit)

| Axis | Limit | Oracle | Oracle Headroom | Strong Baseline (`ctrl4`) | Strong Baseline Status |
|---|---:|---:|---:|---:|---|
| `view_err` (Clean views rel L2) | `0.04100` | `0.03025` | `+26.2%` | `0.04236` | FAIL (`-3.3%`) |
| `thin_err` (Thin vessels `<0.75 mm` rel L2) | `0.09800` | `0.08210` | `+16.2%` | `0.11488` | FAIL (`-17.2%`) |
| `diff_err` (Temporal diff rel L2) | `0.17000` | `0.14325` | `+15.7%` | `0.31932` | FAIL (`-87.8%`) |
| `width_err` (Branch `R` RMS) | `0.03750` | `0.02586` | `+31.1%` | `0.02608` | PASS (`+30.4%`) |
| `shift_err` (Detector `D` RMS, px) | `0.06050` | `0.04843` | `+19.9%` | `0.05133` | PASS (`+15.2%`) |
| `spurious_err` (Excess on `P<0.02`) | `0.00457` | `0.00385` | `+15.8%` | `0.00940` | FAIL (`-105.7%`) |

### Per-Regime Oracle Headroom Summary

| Regime | `F` | `view` | `thin` | `diff` | `width` | `shift` | `spurious` | Min Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R01_nominal_dsa` | 20 | +54.3% | +42.7% | +43.4% | +57.7% | +50.4% | +47.4% | **+42.7%** |
| `R02_limited_arc` | 18 | +36.6% | +31.8% | +29.9% | +37.2% | +37.2% | +28.6% | **+28.6%** |
| `R03_high_noise` | 20 | +40.6% | +33.2% | +31.1% | +41.9% | +28.8% | +31.0% | **+28.8%** |
| `R04_heavy_residual_background` | 19 | +39.8% | +38.9% | +36.8% | +44.7% | +34.5% | +42.0% | **+34.5%** |
| `R05_abrupt_detector_motion` | 18 | +43.2% | +38.5% | +33.4% | +54.8% | +28.8% | +31.0% | **+28.8%** |
| `R06_narrow_rapid_bolus` | 19 | +43.7% | +34.1% | +43.7% | +55.4% | +30.4% | +45.1% | **+30.4%** |
| `R07_wide_vessel_heterogeneity` | 18 | +41.1% | +28.7% | +28.8% | +35.9% | +46.7% | +31.9% | **+28.7%** |
| `R08_sparse_views_15` | 15 | +38.7% | +28.6% | +30.8% | +44.7% | +46.3% | +33.5% | **+28.6%** |
| `R09_dense_overlapping_junctions` | 19 | +48.8% | +26.5% | +33.7% | +48.9% | +48.9% | +38.4% | **+26.5%** |
| `R10_strong_line_artifacts` | 19 | +38.0% | +35.7% | +32.2% | +51.1% | +33.7% | +34.4% | **+32.2%** |
| `R11_heterogeneous_transit_attenuation` | 20 | +42.6% | +27.3% | +35.2% | +44.1% | +38.1% | +40.3% | **+27.3%** |
| `R12_sparse_views_17_combined_stress` | 17 | +34.6% | +23.0% | +28.8% | +39.9% | +42.9% | +32.4% | **+23.0%** |

## 5. Verdict
All blind independence, real-BME-systems authenticity, anti-bypass, determinism, memory/runtime budget, wrong-control discrimination (`4 / 4` failed), Harbor double baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions), and `>= 15%` fair oracle headroom checks pass cleanly. Status: **`ready_for_c`**.
