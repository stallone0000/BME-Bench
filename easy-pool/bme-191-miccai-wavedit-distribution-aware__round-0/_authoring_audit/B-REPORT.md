# Role B Blind Independent Verifier Report (`bme-191-miccai-wavedit-distribution-aware`)

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or running any verifier code, only agent-visible files were inspected (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`). `solution/` and Role A's private files were **never read** prior to freezing `tests/`.

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed (`ANONYMITY_SCAN_CLEAN`). Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks in `instruction.md`, `task.toml`, `environment/**`, `tests/test.sh`, or `tests/verify_suite.py`. The collective MIT `tests/LICENSE` notice was preserved untouched.
- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized base image `bmebench-base-imaging-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Confirmed authentic 3D Haar wavelet flow-matching ODE integration and uncertainty-weighted spatial risk tracking built directly on the upstream PyTorch 3D wavelet (`haar.py`), volumetric flow driver (`flow.py`), heteroscedastic velocity objective (`objective.py`), and ODE sampler (`sampling.py`).
- **Contract Clarity**: `environment/CONTRACT.md` unambiguously defines the 3D Haar coordinate system, exact partial-volume Gaussian-mixture conditional velocity structure, `objective.weighted_velocity_loss` pointwise formula and tolerance, physical bounds (`[-3, 3]` normalized displacement at `t=0.9` and `t=1.0`; `cost >= -5`), strict 32-call budget, 12-volume evaluation protocol, and exact individual/mean error ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files installed in `tasks/bme-191-miccai-wavedit-distribution-aware/tests/`:
- `test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint, creates `/logs/verifier`, manages temp workspace via `trap cleanup EXIT`, enforces 2-thread CPU caps and 540s watchdog, guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of checks pass, else `0.0`) even on candidate crashes/timeouts.
- `verify_suite.py`: Freshly evaluates candidate code through `VolumeFlow().sample(...)` in float64 no-grad mode with zero network access and strict anti-bypass, immutability, stdout-silence, physical-bound, and quantitative accuracy enforcement.
- `LICENSE`: Preserved collective MIT notice.

### Hidden Test Families (9 Families, 22 Mandatory Checks)

| Family | Cases | Description |
|---|---:|---|
| `integrity_and_antibypass` | 3 | Exact SHA-256 verification (`flow.py`, `haar.py` unchanged; `sampling.py`, `objective.py` modified), clean module import, and direct pointwise unit verification of `objective.weighted_velocity_loss` on non-contiguous strided tensors across `s in [-10, 10]` including the negative `-5.0` floor corner and input immutability. |
| `invariants_and_boundary` | 3 | Non-contiguous strided inputs on minimal `(1,1,8,8,8)` geometry with exact boundary `sigma in {0.002, 0.30}` and physical bounds; cross-case determinism & state independence (`A -> B -> A` interleaved in one process, `max_abs_diff <= 1e-14`); resource/memory budget (`peak RSS <= 3072 MiB`, `torch_num_threads <= 2`). |
| `regime_nominal_adult_t1` | 2 | Adult skull-stripped T1 phantoms (`16x20x20`, `20x20x16`), cortical/WM/ventricular/basal-ganglia anatomy, balanced 3-mode partial-volume mixing with 3D spatial context and cross-band statistics. |
| `regime_microstructure_stiff_hf` | 2 | Fine cortical gyri & focal sub-cortical structures (`16x24x20`, `20x24x16`) with ultra-stiff HF bands (`sigma_lo = 0.002`–`0.0022`) stressing the late-trajectory boundary layer `1 - t in [0.002, 0.02]`. |
| `regime_focal_pathology_shift` | 2 | Focal lesion + edema rim + midline ventricular shift (`20x24x20`, `16x20x24`) with strongly asymmetric partial-volume priors and large displacements (`delta_max = 2.85`–`2.90`). |
| `regime_anisotropic_thick_slice` | 2 | Highly anisotropic acquisitions (`8x28x28` thick-slice and `32x16x16` sagittal-like) with elevated inter-slice (`d +- 1`) context coupling and through-plane wavelet energy. |
| `regime_low_snr_heteroscedastic` | 2 | Low-SNR accelerated volumes (`16x20x20`, `12x24x24`) spanning `sigma` up to `0.30` with strong state- and time-dependent band log-variance swings (`logs in [-10, 10]`). |
| `regime_high_res_multiscale` | 2 | High-resolution multiscale volumes up to max-contract axis size `48` (`24x28x28`, `20x48x24`) with cerebellar/sulcal compartments and cross-band HF energy coupling. |
| `aggregate_12_volume_sla` | 4 | Unweighted 12-volume arithmetic mean checks against `CONTRACT.md` ceilings across all 4 axes (`tissue_intensity <= 2.39e-6`, `directional_detail <= 6.04e-5`, `intermediate_state <= 9.10e-6`, `integrated_risk <= 1.67e-3`). |

Every one of the 12 volumes computes an independent 288-evaluation float64 dense RK4 reference in normalized coordinates (`288 vs 576` convergence verified `< 7e-7` across all 12 volumes and all 4 axes — >40x–5000x tighter than every ceiling) and strictly audits:
- `1 <= calls <= 32`, finite real scalar `t in [0, 1]`, dense CPU float64 `x` with `max(|x|) <= 32`,
- `weighted_velocity_loss` invocation count and pointwise tolerance `1e-10 + 1e-10 * |expected|` on every call,
- zero stdout, read-only input immutability,
- full-grid physical bounds (`disp_mid in [-3, 3]`, `disp_final in [-3, 3]` via `W(J)`, `cost >= -5.0`),
- individual ceilings on all 4 axes.

---

## 3. Discrimination Control Matrix (Private `b-controls/`)

All 5 wrong controls and 1 blind positive sanity check were executed offline (`--network=none --cpus=2`) in fresh containers against the frozen `tests/` suite prior to running Harbor `oracle`:

| Control | Description | Reward | Pass / Total | Failed Families | Mean Tissue (`<=2.39e-6`) | Mean Detail (`<=6.04e-5`) | Mean Mid (`<=9.10e-6`) | Mean Risk (`<=1.67e-3`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `control1_nop` | Untouched starter workspace | **0.0** | 1 / 2 | 1 (integrity) | N/A | N/A | N/A | N/A |
| `control2_standalone_bypass` | Nominal closed-form bypass ignoring field dynamics | **0.0** | 6 / 22 | 7 | `2.952e-2` | `5.208e-1` | `1.411e-1` | `1.914e+0` |
| `control3_decoupled_uniform_heun` | Fixed `objective.py` + 15-step uniform Heun + trap risk | **0.0** | 6 / 22 | 7 | `2.512e-3` | `2.303e-1` | `1.512e-2` | `4.519e-3` |
| `control4_strong_baseline_u_rk4` | Fixed `objective.py` + log-stretched 8-step RK4 in normalized `u(t)` + RK4 Simpson risk (32 calls) | **0.0** | 7 / 22 | 7 | `5.932e-5` (24.8x) | `1.370e-3` (22.7x) | `1.131e-3` (124x) | `3.863e-4` |
| `control5_strong_baseline_u_abm4` | Fixed `objective.py` + 32-call 4th-order ABM4 in `u(t)` on log-stretched `tau` + cubic risk (without exact per-voxel `d_eta` weighting) | **0.0** | 10 / 22 | 6 | `1.119e-5` (4.7x) | `7.697e-5` (1.3x) | `1.987e-5` (2.2x) | `5.755e-4` |
| `blind_positive_etd_abm4` | Blind independent ETD-ABM4 in exact `d_eta` measure + cubic risk quadrature (32 calls) | **1.0** | 22 / 22 | 0 | `3.558e-7` | `4.678e-6` | `1.294e-6` | `1.434e-4` |

Both strong competent baselines (`control4_strong_baseline_u_rk4` and `control5_strong_baseline_u_abm4`) fail decisively (`0.0`) across 3 competing accuracy axes (`tissue_intensity`, `directional_detail`, `intermediate_state`) and 6–7 distinct hidden families.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker` with proxy variables unset:

- **Harbor `oracle`**: `reward.txt = 1.0`, `22 / 22` passed, `0` exceptions, `oracle_verify_sec = 17.002s` (`verifier.timeout_sec = 600.0s` -> **35.3x** margin, well above `>= 4x`), peak RSS `532.02 MiB` (`<= 3072 MiB`), `torch_num_threads = 2`.
- **Harbor `nop`**: `reward.txt = 0.0`, `1 / 2` passed (`file_integrity_and_modifications` failed), `0` exceptions, `0.011s`.

### Oracle vs Strong Baseline vs Ceiling Table

| Axis | Contract Mean Ceiling | Harbor Oracle Mean | Oracle Mean Headroom | Contract Indiv Ceiling | Harbor Oracle Max Indiv | Oracle Indiv Headroom | Strong Baseline B (`u-ABM4`) Mean | Strong Baseline A (`u-RK4`) Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tissue_intensity` | `2.390e-6` | `2.770e-7` | **88.4%** | `6.780e-6` | `5.803e-7` | **91.4%** | `1.119e-5` (FAIL) | `5.932e-5` (FAIL) |
| `directional_detail` | `6.040e-5` | `2.304e-5` | **61.9%** | `1.310e-4` | `6.479e-5` | **50.5%** | `7.697e-5` (FAIL) | `1.370e-3` (FAIL) |
| `intermediate_state` | `9.100e-6` | `1.889e-6` | **79.2%** | `2.180e-5` | `3.289e-6` | **84.9%** | `1.987e-5` (FAIL) | `1.131e-3` (FAIL) |
| `integrated_risk` | `1.670e-3` | `4.078e-4` | **75.6%** | `1.940e-3` | `6.707e-4` | **65.4%** | `5.755e-4` (PASS) | `3.863e-4` (PASS) |

All continuous axes exhibit `>= 50.5%` individual headroom and `>= 61.9%` mean headroom for the Harbor oracle, while cleanly rejecting all 5 independent wrong controls. Temporary verification Docker image `bmebench-b-bme-191-miccai-wavedit-distribution-aware:verify` was removed after verification.
