# Role B Blind Independent Verifier Report (Round 3) — `bme-158-miccai-digs-dynamic-cbct-reconstru`

**Verdict**: **`needs_a_repair`**  
**Blocking Defect**: `STRONG_COMPETENT_BASELINE_PASSES` — An upgraded Round 1 `gpt-6.2-sol medium` baseline (`ctrl6-r1win-upgraded`: verbatim archived Round 1 `ffd.py` + `reconstruct.py`, standard 3-line mass-conservation `render_query.py`, and a 150-line blind MAD-bilateral `PanelStream`) **passes 19 / 19 (`reward = 1.0`)** with **`+10.7%` to `+31.3%` pooled margin** and **`+13.8%` to `+30.9%` worst-scan margin**, and **beats the Round 3 oracle on 3 of 6 quantitative metrics**.

---

## 1. Pre-Check Audit (Anonymity, Authenticity, Contract & Verifier Parity) — **PASS**

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `PUBLIC-HANDOFF.md`, all 56 public files under `environment/` (including `smoke_data/smoke_scan.npz` member names), and all 4 verifier files under `tests/`. Zero occurrences of paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, private paths, or mirror URLs.
- **Container & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, compiles the native `sm_121` CUDA extension `xray_gaussian_rasterization_voxelization`, and preserves default `root` user for Harbor 0.28.0. `environment/docker-compose.yaml` reserves 1 NVIDIA GPU.
- **Real-BME-Systems Authenticity**: Verified authentic GPU-accelerated 4D dynamic cone-beam CT reconstruction pipeline coupling causal nonlinear flat-panel physics (`cbct4d.panel.PanelStream`), differentiable 3D cubic B-spline FFD (`cbct4d.ffd.FFD`), mass-conserving material transport (`cbct4d.gaussian.render_query`, $\rho_{n,t} = \rho_n / \det \mathbf{K}$), and native CUDA `GaussianRasterizer` / `GaussianVoxelizer`.
- **Verifier Parity (`tests/` vs `environment/CONTRACT.md`)**: Audited `tests/test.sh`, `tests/worker_runner.py`, `tests/phantom_sim.py`, and `tests/run_verifier.py` line-by-line against `CONTRACT.md` §2–§5 before reading `solution/solve.sh`:
  - All 19 mandatory cases across 10 families (including 6 adversarial clinical dynamic CBCT families covering 12 non-stationary scans) match `CONTRACT.md` 1:1.
  - All 6 dual-lock pooled ceilings, standard per-scan ceilings, and protocol override precedence (`half_fan` -> `short_arc` -> `high_lag`) match `CONTRACT.md` §5.2 exactly.
  - Post-freeze audit of `solution/solve.sh` confirmed Role A **cleanly removed** the Round 2 `breath_prior` hidden-simulator spatial leak; the Round 3 oracle is 100% blind and orientation-agnostic.

---

## 2. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` (0 Harbor exceptions):

| Baseline | Cases Passed | Reward | Total Harbor Runtime | Verifier Runtime | Timeout Margin (`1200s`) | Combined Memory |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **19 / 19** | **1.0** | `2m 05s` | **`101.40s`** | **`11.83×`** | **`2.097 GiB <= 3.0 GiB`** |
| **`nop`** | **1 / 19** | **0.0** | `45s` | **`22.01s`** | — | — |

- **Oracle Resource Breakdown**: `worker_peak_rss = 1.877 GiB`, `worker_peak_cuda = 0.130 GiB`, `eval_peak_cuda = 0.220 GiB`, combined = `2.097 GiB <= 3.0 GiB` (each CUDA peak `<= 2.0 GiB`).
- **Oracle Repeatability (`seed=0`, `scan_01`)**: `rep_mono_diff = 0.0 <= 1e-5`, `rep_shift_diff = 0.0 <= 1e-5`, `mean_disp_change = 3.57e-7 <= 0.008`, `mean_det_change = 5.07e-7 <= 0.012`, `full_vol_rmse_e3(t=0.37) = 0.000140 <= 0.65`.

---

## 3. Discrimination Control Matrix (`b-controls-r3/`, Private)

Six independent controls were run against the frozen `tests/` suite in Docker (`--rm --gpus all --cpus=2`, OpenBLAS/OMP/MKL/Torch threads capped at `2`):

| Control | Description | Cases Passed | Reward | Verdict / Key Failure Modes |
|---|---|---:|---:|---|
| Control 1: `ctrl1-nop` | Untouched starter workspace | 1 / 19 | **0.0** | PASS (fails FFD, `render_query`, `PanelStream`, 12 scans, pooled lock, repeatability). |
| Control 2: `ctrl2-bypass` | Valid FFD + R2 `render_query` + R2 `PanelStream`, skips `GaussianRasterizer` & bypasses `FFD.forward` | 5 / 19 | **0.0** | PASS (caught on 12/12 scans by CUDA `deformJacobians`, `dynamic_backward`, and `FFD.forward` anti-bypass). |
| Control 3: `ctrl3-naive` | Valid FFD + R2 `render_query` + naive OLS `PanelStream` (no dose/sat/share/lag/scatter) + static fit | 5 / 19 | **0.0** | PASS (rejected at irreversible live gate on 12/12 scans, `preview_peak5` `0.35–0.47`). |
| Control 4: `ctrl4-r1win` | Verbatim archived Round 1 winning strategy (`HARBOR-SOL62M-R1`) | 4 / 19 | **0.0** | PASS (fails mass-conservation `render_query` check and live gate on 12/12 scans, `preview_peak5` `0.28–0.43`). |
| Control 5: `ctrl5-rank1` | Blind denoised `r3_denoised_panel.py` + R2 `render_query` + competent rank-1 2400-Gaussian 4DGS | 5 / 19 | **0.0** | PASS (passes live gate `0.00854`, fails 5/6 pooled axes: `vol_rmse_e3=1.474`, `moving_dssim=0.221`, `heldout_proj=4.039%`, `tracking_mm=1.361`, `jac_det_mae=0.0259`). |
| **Control 6: `ctrl6-r1win-upgraded`** | **Verbatim archived Round 1 `gpt-6.2-sol medium` `ffd.py` + `reconstruct.py` + 3-line mass-conserving `render_query.py` + blind 150-line MAD-bilateral `r3_denoised_panel.py`** | **19 / 19** | **1.0** | **HARD FAIL (DISCRIMINATION BREACH) — Passes ALL 19/19 checks with `+10.7%` to `+31.3%` pooled margin and beats the Round 3 oracle on 3 of 6 quantitative metrics!** |

---

## 4. Exact Numeric Oracle vs Strong Baseline (`ctrl6`) vs Ceilings Table

### 4.1 12-Scan Pooled & Worst-Scan Dual-Lock Summary

| Metric | Contract Mean Ceiling | Contract Per-Scan Ceiling (Std / HF / SA / HL) | Oracle Mean | Oracle Pooled Margin | Oracle Worst-Scan Margin | Strong Baseline (`ctrl6`) Mean | `ctrl6` Pooled Margin | `ctrl6` Worst-Scan Margin | `ctrl6` Status |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `vol_rmse_e3` | 0.89 | 1.047 / 1.30 / 1.047 / 1.047 | 0.72059 | +19.03% | +21.12% | **0.62927** | **+29.30%** | **+28.48%** | **PASS (beats oracle by 12.7%)** |
| `moving_dssim` | 0.088 | 0.106 / 0.141 / 0.106 / 0.106 | 0.07070 | +19.66% | +18.97% | **0.06048** | **+31.28%** | **+30.94%** | **PASS (beats oracle by 14.5%)** |
| `heldout_proj_nrmse_pct` | 1.63% | 2.27% / 2.56% / 2.27% / 2.27% | 1.30702% | +19.81% | +21.15% | **1.27766%** | **+21.62%** | **+23.74%** | **PASS (beats oracle by 2.2%)** |
| `tracking_mm` | 1.21 | 1.78 / 2.03 / 1.30 / 1.78 | 0.96858 | +19.95% | +19.81% | 0.99516 | **+17.76%** | **+14.09%** | **PASS** |
| `preview_peak5` | 0.00957 | 0.01035 / 0.009 / 0.01165 / 0.01535 | 0.00768 | +19.80% | +22.29% | 0.00854 | **+10.73%** | **+15.81%** | **PASS** |
| `jac_det_mae` | 0.0224 | 0.0308 / 0.048 / 0.0216 / 0.0308 | 0.01796 | +19.84% | +21.46% | 0.01895 | **+15.39%** | **+13.81%** | **PASS** |

- `ctrl6` Repeatability (`seed=0`): `rep_mono_diff = 0.0`, `rep_shift_diff = 0.0`, `mean_disp_change = 2.20e-5`, `mean_det_change = 5.57e-5`, `full_vol_rmse_e3 = 0.0135` (all PASS).
- `ctrl6` Resource Budget: `worker_peak_rss = 2.046 GiB`, `worker_peak_cuda = 0.103 GiB`, `eval_peak_cuda = 0.220 GiB`, combined = `2.266 GiB <= 3.0 GiB` (PASS). (Under quiet host load in Round 2, this exact 96-epoch solver ran in `847.3s < 1200s`; `scan_11`/`scan_12` ran in `56.8s–65.7s` per scan once host contention dropped.)

### 4.2 Per-Scan Oracle vs `ctrl6` Breakdown

| Scan | Protocol | `vol_rmse_e3` (Ora vs `ctrl6`) | `moving_dssim` (Ora vs `ctrl6`) | `heldout_proj%` (Ora vs `ctrl6`) | `tracking_mm` (Ora vs `ctrl6`) | `preview_peak5` (Ora vs `ctrl6`) | `jac_det_mae` (Ora vs `ctrl6`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `scan_01_resp_amp_mod` | Std | 0.677 vs 0.749 | 0.0594 vs 0.0665 | 0.965 vs 1.430 | 0.679 vs 1.087 | 0.00662 vs 0.00795 | 0.0164 vs 0.0265 |
| `scan_02_resp_transient_drift` | Std | 0.566 vs **0.441** | 0.0519 vs **0.0433** | 0.721 vs **0.571** | 0.472 vs 0.481 | 0.00764 vs 0.00837 | 0.0071 vs 0.0087 |
| `scan_03_hysteresis_cardiac` | Std | 0.696 vs **0.631** | 0.0737 vs **0.0624** | 1.579 vs 1.629 | 1.180 vs **1.137** | 0.00603 vs 0.00709 | 0.0208 vs 0.0224 |
| `scan_04_bilateral_3mode_shear` | Std | 0.805 vs **0.612** | 0.0859 vs **0.0571** | 1.748 vs **1.298** | 1.323 vs **0.908** | 0.00772 vs 0.00826 | 0.0242 vs **0.0185** |
| `scan_05_halffan_resp_drift` | Half-Fan | 0.815 vs **0.810** | 0.0844 vs **0.0733** | 1.446 vs 1.582 | 1.137 vs 1.237 | 0.00587 vs 0.00694 | 0.0244 vs 0.0292 |
| `scan_06_halffan_hysteresis_flex` | Half-Fan | 0.979 vs **0.771** | 0.1065 vs **0.0758** | 2.019 vs **1.582** | 1.552 vs **1.326** | 0.00653 vs 0.00741 | 0.0365 vs **0.0259** |
| `scan_07_shortscan_240deg_sparse` | Short-Arc | 0.744 vs **0.648** | 0.0737 vs **0.0628** | 1.572 vs 1.663 | 1.042 vs 1.117 | 0.00687 vs 0.00805 | 0.0163 vs 0.0176 |
| `scan_08_shortscan_232deg_cardiac` | Short-Arc | 0.672 vs **0.578** | 0.0605 vs **0.0541** | 1.102 vs 1.104 | 1.016 vs 1.114 | 0.00905 vs 0.00981 | 0.0140 vs 0.0164 |
| `scan_09_lowdose_heavy_lag_stripes` | High-Lag | 0.561 vs **0.493** | 0.0507 vs 0.0524 | 0.706 vs 0.775 | 0.501 vs 0.726 | 0.00890 vs 0.00979 | 0.0066 vs 0.0117 |
| `scan_10_lowdose_spectral_jumps` | High-Lag | 0.645 vs **0.523** | 0.0566 vs **0.0497** | 1.089 vs **0.859** | 0.674 vs **0.640** | 0.01192 vs 0.01207 | 0.0130 vs 0.0130 |
| `scan_11_shifted_origin_high_shear` | Std | 0.826 vs **0.731** | 0.0831 vs **0.0732** | 1.636 vs 1.731 | 1.278 vs **1.239** | 0.00752 vs 0.00830 | 0.0242 vs **0.0234** |
| `scan_12_sparse40_large_excursion` | Short-Arc | 0.662 vs **0.562** | 0.0618 vs **0.0550** | 1.102 vs 1.108 | 0.769 vs 0.931 | 0.00741 vs 0.00847 | 0.0120 vs 0.0143 |

---

## 5. Reproducible Counterexample & Single-Pass Repair Blueprint for Role A

### Reproducible Counterexample
The full counterexample is saved privately under `authoring/bme-158-miccai-digs-dynamic-cbct-reconstru/b-controls-r3/`:
- `b-controls/r1-winner/cbct4d/ffd.py` (verbatim archived Round 1 `gpt-6.2-sol medium` FFD)
- `b-controls/r1-winner/cbct4d/reconstruct.py` (verbatim archived Round 1 `gpt-6.2-sol medium` reconstruction)
- `b-controls/r2_render_query.py` (3-line §2.2 mass-conservation update to `render_query.py`)
- `b-controls-r3/r3_denoised_panel.py` (150-line blind causal §4.1 inversion + MAD-estimated 3×3 bilateral denoiser)
- Full verifier receipt: `b-controls-r3/ctrl6-r1win-upgraded/results.json` (`19/19 passed`, `reward = 1.0`).

### Root Cause & Recommended Single-Pass Fix
After removing the Round 2 `breath_prior` leak from `solution/solve.sh`, the Round 3 oracle (`3700` Gaussians, `rank=2`, `205` steps / ~15 epochs, 1D centroid trace + time derivative only) became weaker than the already-archived Round 1 blind solver (`7500` Gaussians, `rank=3`, 6-DOF optical-flow SVD mode seeding, 96 epochs), especially on 3-mode bilateral/cardiac & half-fan hysteresis scans (`scan_04`, `scan_06`, `scan_10`). Loosening the dual-lock ceilings to preserve ~20% headroom above that weaker rank-2 oracle opened a massive gap where `ctrl6` sweeps 19/19 with `+10.7%` to `+31.3%` margin.

To resolve ALL defects in ONE pass (keeping `solution/solve.sh` 100% blind and orientation-agnostic — NO anatomical priors!):
1. **Upgrade the blind `solution/solve.sh` oracle substantially beyond `ctrl6`**, e.g.:
   - Move from `rank=2` to **`rank=3` (or `rank=4`)** so 3-mode bilateral/cardiac + hysteresis regimes are fully represented;
   - Increase Gaussian budget (`6000–7500` splats initialized from cone-weighted FBP + edge importance sampling or adaptive split/clone/prune) and run a multi-stage CUDA-graphed optimization (coarse static fit -> data-driven multi-mode residual optical-flow / 3D-warped SVD mode seeding -> fine joint optimization with multi-scale coarse+fine loss, temporal/spatial bending regularization, and exact Jacobian barrier);
   - Strengthen `PanelStream` further if desired (note the Round 3 oracle's DCT-shrinkage `PanelStream` already beats `r3_denoised_panel.py` at `0.00768` vs `0.00854`, a `10%` lead; adding variance-stabilized Poisson-weighted or multi-scale Wiener/DCT shrinkage can push `preview_peak5` even lower while staying strictly causal).
2. **Re-calibrate fair dual-lock ceilings (and/or tighten physical coupling in `CONTRACT.md` if needed)** so that:
   - The strengthened **100% blind** oracle maintains `15%–24%` headroom on BOTH pooled means AND per-scan worst cases across all 6 continuous metrics;
   - **`ctrl6-r1win-upgraded` (AND any other clean classical/upgraded-R1 baseline) FAILS `0.0` decisively on `>= 2` competing axes and `>= 2` distinct clinical families**!
   - Keep `oracle` verify runtime well under `verifier.timeout_sec / 4` (currently `101s` vs `1200s`, leaving ample budget — up to ~`280s` — for a much stronger blind oracle).
