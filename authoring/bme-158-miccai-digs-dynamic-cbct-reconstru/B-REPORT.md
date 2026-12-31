# Role B Blind Independent Grader & Real-BME-Systems Verification Report (Round 4)

- **Task ID**: `bme-158-miccai-digs-dynamic-cbct-reconstru`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu`
- **Verifier Verdict**: **`ready_for_c`**
- **Harbor 0.28.0 Double Baseline**: `oracle = 1.0` (`32/32` passed, `0` exceptions, `114.23 s` verify time vs `1200 s` timeout = `10.5x` headroom) | `nop = 0.0` (`1/32` passed, `0` exceptions, `36.37 s`)
- **Wrong-Control Discrimination**: **`6/6` wrong controls failed (`0.0`)**, including the archived Round 1 winning strategy (`ctrl4_r1_winner`) and two bug-free strong competent baselines (`ctrl5_strong_rank1` and `ctrl6_strong_upgraded_r1`).

---

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
Before reading `solution/` or any private authoring files, all 56 agent-visible files (`instruction.md`, `task.toml`, `environment/**`, including `smoke_data/smoke_scan.npz` members and CUDA sources, plus `PUBLIC-HANDOFF.md`) were audited:
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, mirror URL, or private path leaks in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. All `smoke_scan.npz` member timestamps are normalized to `1980-01-01`.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, compiles the native CUDA extension `xray_gaussian_rasterization_voxelization` for `sm_121`, and retains the default root user required by Harbor 0.28.0.
- **Real-BME-Systems Authenticity**: Verified authentic GPU 4D cone-beam CT reconstruction coupled to the real upstream CUDA X-ray Gaussian rasterizer/voxelizer, exact cubic B-spline FFD with analytical spatial Jacobian, mass-conserving attenuation transport ($\rho_{n,t} = \rho_n / \det \mathbf{K}$), stateful causal flat-panel detector physics (lag, retention resets/holds, charge sharing, dose-dependent collection loss, saturation, scatter, dual-energy beam hardening, optical gauges, flux monitors, persistent defects and intermittent stripes), and alternating-arm single-view noisy feature tracking.
- **Contract Consistency**: Verified mathematical sign consistency across `angle2pose`, `getProjectionMatrix`, `Camera`, ray marching, alternating-arm tag projection, and `preview_peak5` nominal-grid resampling. Zero contradictions or undocumented tie-breaks found.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/tests/`)
Designed strictly from `/workspace/CONTRACT.md` without reading `solution/`:
- `tests/clinical_phantoms.py` — Independent deterministic GPU generator for **12 distinct non-stationary clinical thoracic/upper-abdominal dynamic CBCT regimes** (continuous smooth anatomy with torso, lungs, parenchyma, ribs, spine + spinal canal, heart, curved diaphragm dome, liver, trachea/bronchi, pulmonary vascular trees, and 1–2 moving pulmonary nodules; 2- and 3-mode non-stationary diffeomorphic motion fields with exact closed-form spatial Jacobians and exact zero-temporal-mean gauge; Newton inverse warping for continuum mass-conserving reference volumes; 160-sample trilinear cone-beam ray marching; exact §4.1 flat-panel recurrence; exact §4.0 alternating-arm virtual feature tags distinct from tumor evaluation landmarks).
- `tests/cli_worker.py` — Isolated reusable Python CLI worker (`runpy.run_module("cbct4d.reconstruct", run_name="__main__")`) that instruments `GaussianRasterizer.forward` to prove real CUDA `deformJacobians` with $\max|K - I| > 10^{-6}$ receive finite nonzero backward gradients on every scan, while measuring Linux `VmHWM` peak RSS and `torch.cuda.max_memory_allocated()`.
- `tests/verify_all.py` — Executes all 8 adversarial families (`32` mandatory hidden checks), enforces the live-before-disk `PanelStream` gate before writing any `.npz` files, runs independent CUDA voxelization (`GaussianVoxelizer` with transported covariances and CPU-computed 3x3 principal scales) and independent held-out cone-beam rendering (`GaussianRasterizer` with `deformJacobians=K`), checks repeatability and RAM+VRAM limits, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/test.sh` — Entrypoint wrapper with `mkdir -p /logs/verifier`, deterministic 2-thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and `trap cleanup EXIT`.

### Eight Adversarial Hidden Families (`32` Total Mandatory Checks)
| Family | Cases | Scope |
|---|---:|---|
| `F1_ffd_operator` | 3 | Isotropic & anisotropic shifted-origin FFD vs float64 cubic reference, exact knots ($u=0$), exact clamp bounds vs strictly OOB identity Jacobian columns, affine exactness, 10-channel displacement-only mode, spatial FD, and CUDA autograd directional derivatives w.r.t. both `points` and `ctrl_grid`. |
| `F2_gaussian_transport` | 1 | 128-Gaussian nonrigid interior spline integration: single CUDA backend call per fine render path (`compute_cov3D_python=False/True`) and dynamic `query`, transported opacity $\hat{a}=\rho/\det K$ ($\le 10^{-4}$), weighted opacity gradients w.r.t. `_v_grid` & `_t_grid` ($\le 10^{-3}$), covariance-path agreement ($<10^{-4}$), canonical `query(None)` opacity check, and joint projection+volume nonzero finite gradients for all 6 parameter tensors. |
| `F3_live_panel_causality` | 13 | Pre-disk live sequential replay on all 12 clinical regimes (schema, finiteness, nonnegativity, $|\text{shift}|\le 16$ mm, caller-buffer mutation isolation, per-scan `preview_peak5` gate withholding failing scans from offline CLI) + interleaved 2-scan isolation check ($\le 10^{-6}$ vs sequential). |
| `F4_clinical_standard_full360` | 4 | Full $360^\circ$ centered-detector regimes: `R01_mod_resp_lowdose` ($N_t=56$), `R02_hysteresis_drift` ($N_t=52$, shifted origin, resets, gain jump), `R03_deep_transient_nonunif` ($N_t=60$, non-uniform timestamps, 2 stripes), `R04_trimode_cardiac_bilateral` ($N_t=64$, 3 independent modes). |
| `F5_clinical_half_fan_truncation` | 3 | Displaced half-fan regimes (`max|offDetector[0]| > 20%` width): `R05_halffan_drift_full360` (+25%), `R06_halffan_trimode_shear` (-26%, 3-mode shear), `R07_halffan_transient_lowdose` (+24%, deep transient, resets). |
| `F6_clinical_short_arc_sparse` | 3 | Limited-arc sparse-view regimes ($\le 1.5\pi$): `R08_shortarc_235_sparse42` ($235^\circ, N_t=42$), `R09_shortarc_245_hysteresis48` ($245^\circ, N_t=48$, shifted origin), `R10_shortarc_240_trimode50` ($240^\circ, N_t=50$, 3-mode cardiac). |
| `F7_clinical_high_lag_retention` | 2 | High electronic lag ($\sum b_j \ge 0.25$) with retention resets ($r=0$) and holds ($r=1$): `R11_highlag_resets_full360` ($\sum b_j = 0.38$, $I_0=8000$), `R12_highlag_halffan_trimode` ($\sum b_j = 0.36$, half-fan -24%, $I_0=7800$). |
| `F8_pooled_dual_lock_repeatability_resources` | 3 | Pooled unweighted arithmetic mean across all 12 regimes vs dual-lock ceilings, seed-0 repeatability check (`panel.npz`, 6 probe points $\times$ 4 times, full-volume RMSE at $t=0.37$), and RAM+VRAM accounting ($\le 3$ GiB total, $\le 2$ GiB per CUDA peak). |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Fair Headroom Table

| Run | Reward | Passed / Total | Harbor Exceptions | Verify Time | Timeout Ratio | Peak Accounted Memory |
|---|---:|---:|---:|---:|---:|---|
| `harbor run -a oracle` | **1.0** | **32 / 32** | 0 | **114.23 s** | **10.5x** (`1200 s`) | **2308.4 MiB / 3072 MiB** (RSS `1972.5`, Worker CUDA `236.2`, Eval CUDA `335.9`) |
| `harbor run -a nop` | **0.0** | **1 / 32** | 0 | **36.37 s** | — | — |

### Oracle Continuous SLA Headroom (Pooled & Per-Scan Worst Case across 12 Regimes)
| Metric | Oracle Pooled Mean | Pooled Ceiling | Pooled Margin | Worst-Case Per-Scan Margin | Status |
|---|---:|---:|---:|---:|---|
| `vol_rmse_e3` ($10^{-3}\,\text{mm}^{-1}$, ↓) | `0.3174` | `0.600` | **+47.1%** | **+47.3%** (`R06`: `0.352/0.669`) | PASS |
| `moving_dssim` (↓) | `0.01833` | `0.0425` | **+56.9%** | **+55.2%** (`R12`: `0.0217/0.0485`) | PASS |
| `heldout_proj_nrmse_pct` (%, ↓) | `0.4631` | `0.600` | **+22.8%** | **+13.3%** (`R06`: `0.659/0.760`) | PASS |
| `tracking_mm` (mm, ↓) | `0.1892` | `0.233` | **+18.8%** | **+21.9%** (`R08`: `0.237/0.304`) | PASS |
| `preview_peak5` (↓) | `0.00681` | `0.00957` | **+28.8%** | **+25.4%** (`R03`: `0.00791/0.0106`) | PASS |
| `jac_det_mae` (↓) | `0.00519` | `0.00645` | **+19.5%** | **+10.0%** (`R08`: `0.00671/0.00745`) | PASS |

All 6 pooled margins are `>= 18.8%`, with the three binding axes (`tracking_mm` +18.8%, `jac_det_mae` +19.5%, `heldout_proj_nrmse_pct` +22.8%) sitting squarely in the `15%–24%` sweet spot. Repeatability on `R01_mod_resp_lowdose` (seed 0) achieved `panel_mono_diff=0.0`, `mean_disp_change=4.16e-7`, `mean_det_change=1.85e-6`, `vol_rmse_e3_t037=0.00083` ($\ll 0.65$).

---

## 4. Discrimination Matrix (6 Independent Wrong Controls)

All wrong controls were stored privately under `authoring/bme-158-miccai-digs-dynamic-cbct-reconstru/b-controls-r4/` (zero control files in `tasks/`) and evaluated inside fresh containers against the frozen `/tests/test.sh`:

| Control | Description | Passed / Total | Reward | Primary Failing Families & Exact Metrics |
|---|---|---:|---:|---|
| **Control 1: `nop`** | Untouched starter workspace (Harbor `nop`) | `1 / 32` | **0.0** | Fails `F1`, `F2`, `F3`, `F4`, `F5`, `F6`, `F7`, `F8` (`NotImplementedError`). |
| **Control 2: `standalone-bypass`** | Valid `FFD`, `render_query`, `PanelStream`; bypasses `GaussianRasterizer` dynamic grad & `FFD.forward` in hook | `18 / 32` | **0.0** | Passes `F1–F3`; fails **all 12 scans** in `F4–F7` and `F8` on `GaussianRasterizer.forward` CUDA dynamic-grad anti-bypass (`calls=0, dyn_calls=0`). |
| **Control 3: `decoupled-static-naive`** | Valid `FFD` & `render_query`; naive `PanelStream` ignoring lag, charge sharing, dose loss, scatter & gauge outliers | `6 / 32` | **0.0** | Fails **12/12 live gates** in `F3` (`preview_peak5`), withholding all scans from offline CLI and failing `F4–F8`. |
| **Control 4: `r1-winner-archived`** | Exact archived Round 1 `gpt-6.2-sol medium` winning solution (`b-controls/r1-winner/cbct4d`) | `4 / 32` | **0.0** | Fails `F1` (`points` autograd dir-deriv `6.94e-3 >= 5e-3`), `F2` (missing mass conservation `rel_a=9.38e-2 > 1e-4`), `F3` (12/12 live gates under §4.1 dose/charge-sharing law), and `F4–F8`. |
| **Control 5: `strong-rank1-with-tags`** | Bug-free full GPU 4D CBCT solver with exact `FFD`, mass-conserving `render_query`, DCT-denoised `PanelStream`, alternating-arm tag bundle adjustment, and CUDA dynamic fit — restricted to classical **single-mode Rank-1** respiratory motion | `19 / 32` | **0.0** | Passes `F1–F3`, repeatability & resources; fails **12/12 clinical scans** across `F4–F7` and `F8` on **3 pooled / 5 worst-case axes**: `heldout_proj_nrmse_pct=1.296%` (`-116%`), `tracking_mm=1.342 mm` (`-476%`), `jac_det_mae=0.01098` (`-70.2%`), plus worst-case `vol_rmse_e3` (`-7.5%`) and `moving_dssim` (`-27.2%`). |
| **Control 6: `strong-upgraded-r1`** | Bug-free **upgraded Round 1 winning strategy** given exact Round 4 `FFD`, mass-conserving `render_query`, and DCT-denoised `PanelStream` (full multi-rank 4D CUDA Gaussian + FFD optimization from projections only, without alternating-arm tag bundle adjustment) | `19 / 32` | **0.0** | Passes `F1–F3`, repeatability & resources; fails **12/12 clinical scans** across `F4–F7` and `F8` on **4 pooled / 5 worst-case axes**: `moving_dssim=0.05386` (`-26.7%`), `heldout_proj_nrmse_pct=1.540%` (`-156.7%`), `tracking_mm=1.394 mm` (`-498.2%`), `jac_det_mae=0.01584` (`-145.6%`), and worst-case `vol_rmse_e3` (`-41.5%`). |

---

## 5. Hygiene Verification
- Temporary verification Docker image `bmebench-b-bme-158-miccai-digs-dynamic-cbct-reconstru:verify` removed (`docker rmi -f`).
- Zero orphaned `bme-158` containers running or stopped.
- Zero control or temporary files inside `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/`.
- Zero Day-1 provenance leaks across `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/tests/**`.
