# Role B Blind Independent Verifier Report — `bme-158-miccai-digs-dynamic-cbct-reconstru`

## 1. Pre-Check Audit (Public Boundary & Authenticity)
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `PUBLIC-HANDOFF.md`, and all 54 files under `environment/`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, private paths, or mirror URLs found.
- **Container & Base Image Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, compiles the real upstream CUDA extension (`xray_gaussian_rasterization_voxelization`), and preserves the default root user for Harbor 0.28.0 compatibility.
- **Real-BME-Systems Authenticity**: Verified authentic GPU-accelerated 4D dynamic cone-beam CT reconstruction pipeline coupling online flat-panel calibration (`cbct4d.panel.PanelStream`), differentiable 3D cubic B-spline FFD (`cbct4d.ffd.FFD`), `cbct4d.gaussian.GaussianModel`, and the CUDA `GaussianRasterizer` / `GaussianVoxelizer` kernels.
- **Contract Clarity**: `CONTRACT.md` specifies unambiguous coordinate/camera conventions, exact online acquisition and scatter/lag/spectral/noise physics, exact evaluation metrics, and exact dual-lock thresholds.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/tests/`)
No separate `tests/Dockerfile` is used; Harbor 0.28.0 mounts `tests/` into `/tests/` inside `main` and runs `/tests/test.sh` offline (`allow_internet = false`) with `trap cleanup EXIT`.

Files:
- `tests/test.sh`: Executable verifier entrypoint ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written cleanly even on candidate crash/timeout.
- `tests/phantom_sim.py`: Independent analytic 3D thoracic/upper-abdominal dynamic anatomy & diffeomorphic 3D+t motion + flat-panel acquisition simulator generating 12 deterministic clinical regimes on the fly on GPU (`nVoxel = [56, 56, 56]`, `nDetector = [64, 64]`, ribs, spine, lungs with dorsal-ventral gravitational gradient, branching pulmonary vascular trees, heart, curved diaphragm dome, liver, trachea, 1–2 moving pulmonary tumors, exact zero-temporal-mean multi-mode motion with analytical Jacobians and Newton inverse warps, exact 160-sample ray-casting, and exact §4.1 spectral/scatter/gain/Poisson/2-stage lag/electronic-noise/defect/intermittent-stripe acquisition law).
- `tests/worker_runner.py`: Reusable persistent CLI worker invoking `cbct4d.reconstruct` as `__main__` with `--seed 0`, instrumenting `GaussianRasterizer.forward` to verify CUDA `deformJacobians` `[N_g, 3, 3]` usage on every scan, and recording Linux `VmHWM` peak RSS and `torch.cuda.max_memory_allocated()`.
- `tests/run_verifier.py`: Master evaluator implementing 19 mandatory test cases across 10 verification families (including 6 distinct adversarial clinical regimes):
  1. `unit_ffd_and_integration` (3 cases): float64 reference cubic B-spline parity (isotropic, anisotropic, shifted origin, OOB clamped boundary columns, 10-channel displacement-only, knot-sampled affine reproduction), CUDA autograd directional derivative check (`eps=1e-3`), and `GaussianModel` + `render` (two covariance paths `< 1e-4`) + `query` joint gradient check.
  2. `panel_stream_causality` (1 case): Prefix causality and cross-scan isolation checks on `PanelStream`.
  3. **6 Adversarial Clinical/Physical Dynamic CBCT Families (12 scans total)**:
     - `irregular_respiratory_fullfan` (`scan_01_resp_amp_mod`, `scan_02_resp_transient_drift`): amplitude-modulated breathing, baseline drift, deep inhale/exhale transients, non-uniform timestamps, spectral switching, gain jumps.
     - `hysteresis_cardiopulmonary_multimode` (`scan_03_hysteresis_cardiac`, `scan_04_bilateral_3mode_shear`): out-of-phase respiratory hysteresis, 3-mode cardiopulmonary motion (respiratory + bilateral pleural shear + 4.5–5.8 Hz cardiac contraction), lag resets and holds (`retain = 0.0 / 1.0`).
     - `displaced_halffan_truncation` (`scan_05_halffan_resp_drift`, `scan_06_halffan_hysteresis_flex`): laterally displaced half-fan geometries (`offDetector[0] = +88 mm / -92 mm`, 27.5–28.8% of detector width `> 20%` triggering the `2.10` `vol_rmse_e3` ceiling) + gantry flex steps.
     - `shortscan_limited_arc_sparse` (`scan_07_shortscan_240deg_sparse`, `scan_08_shortscan_232deg_cardiac`): limited-arc short-scan trajectories (`240°–242°`) with sparse views (`44–48`).
     - `lowdose_quantum_panel_stress` (`scan_09_lowdose_heavy_lag_stripes`, `scan_10_lowdose_spectral_jumps`): low-dose Poisson/read noise (`I0 = 13,000–13,500`, `sigma_e = 12.5–13.0`), heavy two-stage lag (`mix = [0.17, 0.10]`), rapid spectral switches, multi-step gain jumps, 1.3–1.4% persistent bad pixels + 2 intermittent single-pixel stripes.
     - `anisotropic_compression_anatomical_shift` (`scan_11_shifted_origin_high_shear`, `scan_12_sparse40_large_excursion`): non-zero `offOrigin`, high anisotropic lung compression & shear, sparse `46`-view `250°` short-scan with large hysteresis excursion.
     Each scan independently verifies: live `PanelStream` replay BEFORE scan file creation, CLI execution & `GaussianRasterizer.forward` CUDA `deformJacobians` instrumentation, `panel.npz` parity (`<= 1e-5`), `model.npz` schema/budget, `evaluate_deformation` edge cases + `FFD.forward` rank-4 instrumentation + zero-lattice counterfactual (`<= 1e-5`), central-FD analytical Jacobian consistency (`<= 5e-3`), canonical zero-temporal-mean gauge (`<= 0.25 mm`), diffeomorphic safety (`0.0%` folded, `det(K) in [0.30, 2.50]`), independent CUDA `GaussianVoxelizer` 4D volumes (8 times), independent CUDA `GaussianRasterizer` held-out unseen projections (6 views/times), and all 6 per-scan quantitative ceilings.
  4. `pooled_dual_lock` (1 case): Unweighted 12-scan mean dual-lock ceilings across all 6 metrics.
  5. `repeatability_and_resources` (2 cases): `seed=0` repeatability on `scan_01` (`panel <= 1e-5`, disp change `<= 0.008`, det change `<= 0.012`, full-volume RMSE at `t=0.37` `<= 0.65`) and combined resource budget (`worker RSS + max(worker CUDA, eval CUDA) <= 3 GiB`, each CUDA `<= 2 GiB`).

## 3. Discrimination Control Matrix (`b-controls/`, Private)

All 4 independent wrong controls were executed against the exact frozen `tests/` suite in Docker (`--rm --gpus all --cpus=2`, thread caps `=2`):

| Control | Description | Cases Passed | Reward | Key Failure Modes |
|---|---|---:|---:|---|
| Control 1: `nop` | Untouched starter workspace | 1 / 19 | **0.0** | Fails all FFD, PanelStream, CLI, 12 clinical scans, pooled lock, repeatability (`NotImplementedError`). |
| Control 2: `standalone-bypass` | Exact `FFD` + strong `PanelStream`, but skips `GaussianRasterizer` during fit and evaluates analytic deformation bypassing `FFD.forward` | 5 / 19 | **0.0** | Passes unit/causality/memory; caught on 12/12 scans by `FFD.forward` anti-bypass & `GaussianRasterizer` `deformJacobians` instrumentation. |
| Control 3: `decoupled-static-naive` | Exact `FFD`, naive OLS `PanelStream` ignoring lag/scatter/beam-hardening/outliers, static-only CUDA Gaussian splatting (`u=0, K=I`) | 5 / 19 | **0.0** | Fails ALL 6 pooled metrics (`vol_rmse_e3=4.95`, `moving_dssim=0.707`, `heldout_proj_nrmse_pct=22.44%`, `tracking_mm=3.99 mm`, `preview_mae=0.304`, `jac_det_mae=0.0525`) and 12/12 scans. |
| Control 4: `strong-competent-baseline` | Exact `FFD`, full robust online `PanelStream` (LOO gauge, trimmed monitor, exact 2-stage lag, harmonic inpainting, fixed-point scatter, Newton beam-hardening), full GPU 2-stage coarse-to-fine `GaussianModel` + rank-1 B-spline FFD through `GaussianRasterizer(deformJacobians=K)` | 5 / 19 | **0.0** | Passes unit/causality/invariants/memory and passes pooled `vol_rmse_e3` (`1.396`), `tracking_mm` (`1.485`), `preview_mae` (`0.00791`), `jac_det_mae` (`0.0272`); **fails ALL 6 clinical families (0/12 scans)**, fails pooled & worst `moving_dssim` (`0.2339` vs `0.171`, `-36.8%` / `-39.8%`), fails pooled & worst `heldout_proj_nrmse_pct` (`3.682%` vs `1.71%`, `-115.3%` / `-101.3%`), and fails `repeatability_seed0`. |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, **19 / 19** cases passed, **0 exceptions**, total Harbor job runtime `4m 16s`, verifier runtime **`235.9s`** (`7.6×` below `verifier.timeout_sec = 1800.0`).
- **`nop`**: `reward = 0.0`, **1 / 19** cases passed, **0 exceptions**, total Harbor job runtime `36s`.
- **Oracle Resource Budget**: `worker_peak_rss = 2.183 GiB`, `worker_peak_cuda = 0.108 GiB`, `eval_peak_cuda = 0.108 GiB`, **combined = `2.291 GiB <= 3.000 GiB`** (`726 MiB` margin).
- **Oracle Repeatability (`seed=0`)**: `panel_diff = 0.0`, `mean_disp_change = 0.00137 <= 0.008`, `mean_det_change = 0.00199 <= 0.012`, `full_vol_rmse_e3(t=0.37) = 0.101 <= 0.65`.

### Oracle vs Strong Baseline vs Contract Ceilings (12-Scan Dual-Lock)

| Metric | Contract Mean Ceiling | Contract Per-Scan Ceiling | Oracle Mean | Oracle Pooled Headroom | Oracle Worst-Scan Headroom | Strong Baseline (`ctrl4`) Mean | `ctrl4` Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `vol_rmse_e3` | 1.72 | 1.80 (2.10 half-fan) | **0.8673** | **+49.57%** | **+38.04%** | 1.3961 | PASS mean |
| `moving_dssim` | 0.171 | 0.207 | **0.1350** | **+21.04%** | **+6.75%** | 0.2339 | **FAIL (-36.8%)** |
| `heldout_proj_nrmse_pct` | 1.71% | 2.31% | **1.0005%** | **+41.49%** | **+40.75%** | 3.6820% | **FAIL (-115.3%)** |
| `tracking_mm` | 2.04 | 3.07 | **1.6852** | **+17.39%** | **+23.48%** | 1.4846 | PASS |
| `preview_mae` | 0.01365 | max(0.02442, 0.0222·P̄) | **0.00845** | **+38.09%** | **+54.64%** | 0.00791 | PASS |
| `jac_det_mae` | 0.0445 | 0.0639 | **0.02014** | **+54.75%** | **+60.24%** | 0.02722 | PASS |

All 6 continuous pooled SLAs satisfy `>= 15%` fair oracle headroom (with the two binding axes `tracking_mm` at `+17.39%` and `moving_dssim` at `+21.04%` squarely in the `15%–24%` sweet spot), while the strong competent baseline fails `0.0` overall across all 6 clinical families and 3 distinct failure axes (`moving_dssim`, `heldout_proj_nrmse_pct`, and `repeatability_seed0`).
