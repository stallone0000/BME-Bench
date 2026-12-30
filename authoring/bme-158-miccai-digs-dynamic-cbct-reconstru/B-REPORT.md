# Role B Blind Independent Verifier Report (Round 2) — `bme-158-miccai-digs-dynamic-cbct-reconstru`

## 1. Pre-Check Audit (Public Boundary, Anonymity & Authenticity)
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `PUBLIC-HANDOFF.md`, and all 54 files under `environment/` (including `smoke_data/smoke_scan.npz` member names). Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, private paths, or mirror URLs found.
- **Container & Base Image Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, compiles the upstream CUDA extension (`xray_gaussian_rasterization_voxelization`), and preserves the default root user for Harbor 0.28.0 compatibility.
- **Real-BME-Systems Authenticity**: Verified authentic GPU-accelerated 4D dynamic cone-beam CT reconstruction pipeline tightly coupling causal nonlinear flat-panel calibration (`cbct4d.panel.PanelStream`), differentiable 3D cubic B-spline FFD (`cbct4d.ffd.FFD`), mass-conserving material-transport `cbct4d.gaussian` rendering/voxelization ($\rho_{n,t} = \rho_n / \det \mathbf{K}$), and the native CUDA `GaussianRasterizer` / `GaussianVoxelizer` kernels.
- **Contract Clarity**: `CONTRACT.md` specifies unambiguous normalized world/camera coordinates, exact mass-conservation and nonlinear detector acquisition physics (§2.2, §4.1), exact `preview_peak5` / SSIM / ray-casting definitions (§5.2), protocol-specific ceilings (half-fan and short-arc precedence), and repeatability/resource limits (§5.3).

## 2. Independent Hidden Verifier Architecture (`tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/tests/`)
No separate `tests/Dockerfile` is used; Harbor 0.28.0 copies `tests/` into `/tests/` inside `main` and runs `/tests/test.sh` offline (`allow_internet = false`) with `trap cleanup EXIT`.

Files:
- `tests/test.sh`: Executable verifier entrypoint ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written cleanly even on candidate crash/timeout.
- `tests/phantom_sim.py`: Independent analytic 3D thoracic/upper-abdominal dynamic anatomy & diffeomorphic 3D+t motion + nonlinear flat-panel simulator generating 12 deterministic clinical regimes on GPU (`nVoxel = [56, 56, 56]`, `nDetector = [64, 64]`), exact mass-conserving reference volumes $\phi_0(\mathbf{x}_0) / \det\mathbf{K}(\mathbf{x}_0, t)$, exact 160-sample ray-casting, and exact §4.1 acquisition physics (dual-energy transmission, separable reflected-boundary scatter, gain jumps, Poisson quantum noise, slow dose state $A$ + column mean $\overline{A}$ collection efficiency $\eta_k$, saturating charge response $Q_k$, charge sharing $S_k$, two-stage electronic lag $H_{kj}$ with resets/holds, electronic Gaussian read noise, persistent bad pixels, and intermittent readout stripes).
- `tests/worker_runner.py`: Reusable persistent CLI worker invoking `cbct4d.reconstruct` as `__main__` with `--seed 0`, instrumenting `GaussianRasterizer.forward` to verify CUDA `deformJacobians` `[N_g, 3, 3]` usage AND finite nonzero backward gradients through genuinely dynamic renders ($\max|\mathbf{K}-\mathbf{I}| > 10^{-6}$) on every scan, and tracking Linux `VmHWM` peak RSS and `torch.cuda.max_memory_allocated()`.
- `tests/run_verifier.py`: Master evaluator implementing **19 mandatory test cases** across 10 families (including 6 adversarial clinical dynamic CBCT families). Audited line-by-line against `CONTRACT.md` and patched two defensive edge cases (exact positional `opacities` index in `GaussianRasterizer.forward` vs `GaussianVoxelizer.forward` mock capture, and safe slicing `min(32, len(xyz))` in batch-consistency probe):
  1. `unit_ffd_and_integration` (3 cases): Float64 reference cubic B-spline parity (isotropic, anisotropic, shifted origin, OOB clamped columns, 10-channel displacement-only, knot-sampled affine reproduction), CUDA autograd directional derivatives (`eps=1e-3`), and `GaussianModel` + `render` (both covariance paths `< 1e-4`) + `query` mass-conservation opacity audit (`<= 1e-4` rel err) & VJP audit through spatial and temporal grids (`<= 1e-3` rel L2 err) + nonzero finite gradients for all 6 parameter groups.
  2. `panel_stream_causality` (1 case): Interleaved two-scan replay verifying strict causality and cross-scan state isolation (`<= 1e-6`).
  3. **6 Adversarial Clinical/Physical Dynamic CBCT Families (12 scans total)**:
     - `irregular_respiratory_fullfan` (`scan_01_resp_amp_mod`, `scan_02_resp_transient_drift`)
     - `hysteresis_cardiopulmonary_multimode` (`scan_03_hysteresis_cardiac`, `scan_04_bilateral_3mode_shear`)
     - `displaced_halffan_truncation` (`scan_05_halffan_resp_drift`, `scan_06_halffan_hysteresis_flex`) — `offDetector[0] = +88 / -92 mm` (`27.5–28.8% > 20%`, half-fan limits)
     - `shortscan_limited_arc_sparse` (`scan_07_shortscan_240deg_sparse`, `scan_08_shortscan_232deg_cardiac`) — `240°–242° <= 270°` (short-arc limits)
     - `lowdose_quantum_panel_stress` (`scan_09_lowdose_heavy_lag_stripes`, `scan_10_lowdose_spectral_jumps`)
     - `anisotropic_compression_anatomical_shift` (`scan_11_shifted_origin_high_shear`, `scan_12_sparse40_large_excursion` — `250°` short-arc)
     Each scan independently enforces: live `PanelStream` replay BEFORE scan `.npz` creation + irreversible `preview_peak5` live gate (withholding failing scans from offline CLI while still evaluating remaining live streams), CLI execution + CUDA `deformJacobians` & `dynamic_backward` instrumentation, `panel.npz` parity (`<= 1e-5`), `model.npz` schema/budget, `evaluate_deformation` edge cases + rank-4 `FFD.forward` anti-bypass + zero-lattice counterfactual (`<= 1e-5`), mixed-batch unordered/repeated time consistency at `[6, 1, 4, 1]` (`<= 1e-5`), central-FD analytical Jacobian consistency (`<= 5e-3`), canonical zero-temporal-mean gauge (`<= 0.25 mm`), diffeomorphic non-folding safety (`0.0%` folded, `det(K) in [0.30, 2.50]`), independent mass-conserving CUDA `GaussianVoxelizer` 4D volumes (8 times), independent mass-conserving CUDA `GaussianRasterizer` held-out projections (6 unseen views/times), and all 6 per-scan protocol-aware ceilings.
  4. `pooled_dual_lock` (1 case): Unweighted 12-scan mean dual-lock ceilings across all 6 metrics.
  5. `repeatability_and_resources` (2 cases): `seed=0` repeatability on `scan_01` and combined resource budget (`worker RSS + max(worker CUDA, eval CUDA) <= 3 GiB`, each CUDA `<= 2 GiB`).

## 3. Discrimination Control Matrix (`b-controls/`, Private)

All **5 independent wrong controls** (including both the verbatim archived Round 1 `gpt-6.2-sol medium` winning solution AND its Round 2-upgraded strong-competent-baseline counterpart) were executed against the frozen `tests/` suite in Docker (`--rm --gpus all --cpus=2`, thread caps `=2`):

| Control | Description | Cases Passed | Reward | Key Failure Modes |
|---|---|---:|---:|---|
| Control 1: `nop` | Untouched starter workspace | 1 / 19 | **0.0** | Fails FFD, `render_query` integration, `PanelStream` causality, all 12 clinical scans, pooled lock, and repeatability (`NotImplementedError`). |
| Control 2: `standalone-bypass` | Exact `FFD` + exact R2 mass-conserving `render_query.py` + exact R2 `PanelStream`, but skips `GaussianRasterizer` in fit and bypasses `FFD.forward` in `evaluate_deformation` | 5 / 19 | **0.0** | Passes unit/causality/live gate/memory; caught on 12/12 scans by `rasterizer_deform_jac_cuda: false`, `dynamic_backward: false`, and `FFD.forward` anti-bypass. |
| Control 3: `decoupled-static-naive` | Exact `FFD` + exact R2 `render_query.py` + naive OLS `PanelStream` (ignoring dose/saturation/sharing/lag/scatter/outliers) + static reconstruction | 5 / 19 | **0.0** | Rejected at irreversible live gate on 12/12 scans (`scan_01 preview_peak5 = 0.3516` vs `0.02`, pooled `preview_peak5` fails). |
| Control 4: `r1-winner-archived` | **Exact verbatim archived Round 1 winning strategy (`HARBOR-SOL62M-R1`)** | 4 / 19 | **0.0** | Fails `gaussian_model_render_query_integration` (missing mass conservation $\rho/\det K$) and rejected at live gate on 12/12 scans (`preview_peak5 = 0.275–0.428` vs `0.015–0.02`, ignoring slow dose state, saturation, and charge sharing). |
| Control 5: `r2-strong-competent-baseline` | **Round 1 winning solver (`ffd.py` + FDK/rank-3 B-spline FFD/Bernstein-bounded `reconstruct.py`) upgraded with exact Round 2 `PanelStream` and exact Round 2 mass-conserving `render_query.py`** | 14 / 19 | **0.0** | Passes unit, causality, live gate (`preview_peak5 = 0.00980`), all hard invariants, `vol_rmse_e3` (`0.624`), `moving_dssim` (`0.0646`), repeatability, and memory; **fails `0.0` overall on 3 distinct competing pooled axes** (`heldout_proj_nrmse_pct`: `1.280%` vs `1.04%` [`-23.1%`], `tracking_mm`: `0.997 mm` vs `0.795 mm` [`-25.4%`], `jac_det_mae`: `0.01896` vs `0.0137` [`-38.4%`]) **and 2 distinct clinical families** (`displaced_halffan_truncation`: `scan_05` `1.558% > 1.42%`, `scan_06` `1.549% > 1.42%`; `shortscan_limited_arc_sparse`: `scan_07` `1.101 > 0.94` & `0.01691 > 0.0148`, `scan_08` `1.112 > 0.94` & `0.01640 > 0.0148`). |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, **19 / 19** cases passed, **0 exceptions**, total Harbor job runtime `4m 43s`, verifier runtime **`268.06s`** (`6.71×` below `verifier.timeout_sec = 1800.0`).
- **`nop`**: `reward = 0.0`, **1 / 19** cases passed, **0 exceptions**, total Harbor job runtime `31s`, verifier runtime `15.19s`.
- **Oracle Resource Budget**: `worker_peak_rss = 2.189 GiB`, `worker_peak_cuda = 0.107 GiB`, `eval_peak_cuda = 0.192 GiB`, **combined = `2.381 GiB <= 3.000 GiB`** (`634 MiB` margin).
- **Oracle Repeatability (`seed=0`)**: `rep_mono_diff = 0.0`, `rep_shift_diff = 0.0`, `mean_disp_change = 0.000403 <= 0.008`, `mean_det_change = 0.00110 <= 0.012`, `full_vol_rmse_e3(t=0.37) = 0.0243 <= 0.65`.

### Oracle vs Strong Competent Baseline (`ctrl5`) vs Contract Ceilings (12-Scan Dual-Lock)

| Metric | Contract Mean Ceiling | Contract Per-Scan Ceiling (Std / Half-Fan / Short-Arc) | Oracle Mean | Oracle Pooled Headroom | Oracle Worst-Scan Headroom | Strong Baseline (`ctrl5`) Mean | `ctrl5` Status |
|---|---:|---|---:|---:|---:|---:|---|
| `vol_rmse_e3` | 0.695 | 0.905 | **0.5703** | **+17.95%** | **+17.71%** | 0.6239 | PASS |
| `moving_dssim` | 0.072 | 0.095 | **0.05832** | **+19.00%** | **+19.60%** | 0.06460 | PASS |
| `heldout_proj_nrmse_pct` | 1.04% | 1.89% / 1.42% / 1.89% | **0.8522%** | **+18.06%** | **+18.56%** | 1.2799% | **FAIL (-23.1% mean, -9.7% worst)** |
| `tracking_mm` | 0.795 | 1.41 / 1.48 / 0.94 | **0.6232** | **+21.61%** | **+18.84%** | 0.9966 | **FAIL (-25.4% mean, -18.3% worst)** |
| `preview_peak5` | 0.013 | 0.02 / 0.02 / 0.015 | **0.01054** | **+18.91%** | **+19.59%** | 0.00980 | PASS |
| `jac_det_mae` | 0.0137 | 0.028 / 0.029 / 0.0148 | **0.01110** | **+18.98%** | **+20.00%** | 0.01896 | **FAIL (-38.4% mean, -14.3% worst)** |

Every single continuous metric achieves **`+17.7%` to `+21.6%` oracle headroom** on BOTH pooled means AND per-scan worst cases (squarely inside the `15%–24%` sweet spot), while both the archived Round 1 winning solution and its upgraded Round 2 strong-competent-baseline fail `0.0` decisively across multiple competing axes and clinical families. Status: **`ready_for_c`**.
