# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 4)

- **Task ID**: `bme-158-miccai-digs-dynamic-cbct-reconstru`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`)
- **Audit Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`** (`0` defects)
- **Harbor 0.28.0 Receipts Verified**: `oracle = 1.0` (`32/32`, `0` exceptions, `114.23 s`) | `nop = 0.0` (`1/32`, `0` exceptions)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repository Grounding

| Gate | Evidence Verified | Status |
|---|---|---|
| **Publication Year** | `seed_spec.json` confirms `pub_year = 2025` (MICCAI 2025, `arXiv:2506.22280v1`, 27 Jun 2025). | **PASS** |
| **Full-Text Paper (`paper.pdf` + `paper.txt`)** | `paper.pdf` exists (`1,243,879 bytes`, valid `%PDF-1.5` with `11` pages and intact `%%EOF`); `paper.txt` exists (`26,989 bytes` $\ge 14,000$ chars, matching full paper text). | **PASS** |
| **Paper-to-Repo Mapping (`PROVENANCE.md`)** | Maps Paper Sec. 3.1 Eq.(1)–(4), Sec. 3.2 Eq.(5)–(8), Sec. 3.3 Eq.(9)–(11), and Sec. 4.1–4.3 / Sec. 5 directly to upstream repository files (`cuda_rasterizer/`, `cuda_voxelizer/`, `gaussian_model.py`, `render_query.py`, `cameras.py`, `dataset_readers.py`, `graphics_utils.py`, `gaussian_utils.py`) and cleaned task workspace files, with transparent documentation of ARM64/CUDA 13.0 fixes and Round 1–4 benchmark extensions. | **PASS** |
| **Upstream Repo & Critical-Path Integration** | `upstream-repo/` exists with exact `HEAD == 575539cdb5b36592a2f1a26dceabebb723b02996`. Native CUDA extension `xray_gaussian_rasterization_voxelization` is compiled for `sm_121` and executed on the critical path (`525` dynamic CUDA `GaussianRasterizer.forward` calls with non-identity `deformJacobians` and verified nonzero backward gradients per scan; `standalone-bypass == 0.0`). | **PASS** |

---

## 2. Day-1 Anonymity, Hygiene & Zero Provenance Leak Audit

- **Exhaustive Leak Scan (`tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/**`)**: Case-insensitive regex audit across all task files (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title/acronym (`digs`), venue (`miccai`), authors/institutions (`yuliang`, `imraj`, `thielemans`, `mcclelland`, `hawkes`, `elekta`, `ucl.ac.uk`), identifiers/URLs (`2506.22280`, `arxiv`, `biorxiv`, `doi.org`, `github`, `gitlab`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **Archive Metadata Hygiene**: All 19 `.npy` members of `environment/smoke_data/smoke_scan.npz` have normalized ZIP timestamps `(1980, 1, 1, 0, 0, 0)`.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `category = "T02_BIIP_TECH"`, `gpus = 1`, `memory_mb = 4096`, `verifier.timeout_sec = 1200.0`, and **no** `[verifier.environment]` block.
- **Container & Host Hygiene**: No stray `bme-158` containers or temporary verification images remain on the host.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Imaging Computation**: The task genuinely executes GPU 4D cone-beam CT reconstruction coupling:
  1. Upstream CUDA X-ray cone-beam Gaussian rasterization and 3D voxelization (`xray_gaussian_rasterization_voxelization`),
  2. Differentiable 3D uniform cubic B-spline Free-Form Deformation (`cbct4d.ffd.FFD`) with exact analytical spatial Jacobian $\mathbf{K} = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}$,
  3. Local mass-conserving attenuation transport ($\rho_{n,t} = \rho_n / \det \mathbf{K}$, $\boldsymbol{\Sigma}_{n,t} = \mathbf{K}\boldsymbol{\Sigma}_{n,0}\mathbf{K}^T$),
  4. Causal frame-by-frame flat-panel detector physics (dual-store electronic lag with resets/holds, charge sharing, slow dose-dependent collection efficiency, charge saturation, scatter, dual-energy beam hardening, optical gauge/flux monitor consensus, defective pixels/stripes), and
  5. Unbinned joint 4D reconstruction combining alternating-arm noisy single-view feature bundle adjustment with CUDA-differentiable cone-beam projection fitting.
- **Dockerfile & Runtime Compliance**:
  - `environment/Dockerfile` builds from authorized base `bmebench-base-imaging-gpu:arm64`, installs `libglm-dev`, compiles the local CUDA extension with `TORCH_CUDA_ARCH_LIST="12.1"`, keeps default `root` user, and runs 100% offline deterministically.
  - `environment/docker-compose.yaml` configures 1 NVIDIA GPU reservation cleanly without extra Linux capabilities.
  - **Memory Budget**: Verified peak accounted RAM+VRAM is `2308.42 MiB` (`1972.52 MiB` worker RSS + `max(236.24, 335.89) MiB` CUDA allocated), well within the `3072 MiB` (3 GiB) total and `2048 MiB` (2 GiB) per-CUDA-peak ceilings.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut / No Recipe Leak**: `CONTRACT.md` defines the exact forward physical model, coordinate/sign conventions, API contracts, hard invariants, and evaluation metrics/thresholds without leaking inverse solver recipes (no mention of leave-one-out gauge consensus, harmonic inpainting, Richardson deconvolution, 4x4 DCT patch denoising, IRLS ray-plane triangulation, SVD axial parallax seeding, or optimizer hyperparameters).
- **No Cheating in `solution/solve.sh`**: Inspected all 692 lines of `solution/solve.sh`. Zero references to `/tests`, zero hardcoded phantom templates or case identifiers; runs completely blind on arbitrary clinical scans.
- **Discrimination Verification (`b-controls-r4/logs/`)**: Independently confirmed all 6 wrong controls fail (`reward = 0.0`):
  - `nop`: `1/32` (`0.0`) — starter `NotImplementedError` across F1–F8.
  - `ctrl2_bypass`: `18/32` (`0.0`) — fails all 12 scans (F4–F7) and F8 on `GaussianRasterizer.forward` CUDA dynamic-grad anti-bypass.
  - `ctrl3_naive`: `6/32` (`0.0`) — fails 12/12 live gates in F3, withholding all scans from offline CLI.
  - `ctrl4_r1_winner` (archived Round 1 `gpt-6.2-sol medium` winning solution): `4/32` (`0.0`) — fails F1, F2, F3 (12/12 live gates), and F4–F8.
  - `ctrl5_strong_rank1` (competent bug-free GPU 4D solver with tags restricted to Rank-1 motion): `19/32` (`0.0`) — fails all 12 clinical scans across F4–F7 and F8 pooled dual-lock.
  - `ctrl6_strong_upgraded_r1` (competent bug-free upgraded Round 1 winning strategy with exact Round 4 FFD/transport/panel but without tag bundle adjustment): `19/32` (`0.0`) — fails all 12 clinical scans across F4–F7 and F8 pooled dual-lock.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Both Harbor 0.28.0 receipt directories under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` were inspected directly and confirmed strictly newer (`16:08:59` and `16:10:13`) than all files in `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/` (`<= 16:06:34`):

| Receipt | Trial ID | `reward.txt` | `exception_info` | `results.json` | Runtime |
|---|---|---:|---|---|---|
| **Oracle** | `bme-158-miccai-digs-dynamic-cbct__6scT99b` | `1.0` | `null` | `32/32` passed (`0` fail) across `F1–F8` | `114.23 s` (`10.5x` below `1200 s`) |
| **Nop** | `bme-158-miccai-digs-dynamic-cbct__QLzSBe3` | `0.0` | `null` | `1/32` passed (`31` fail cleanly on `NotImplementedError`) | `66.5 s` total trial |

### Verified Oracle Continuous Headroom (`verifier/results.json`)
| Metric | Oracle Mean | Pooled Limit | Pooled Margin | Worst-Case Per-Scan Margin |
|---|---:|---:|---:|---:|
| `vol_rmse_e3` ($10^{-3}\,\text{mm}^{-1}$, ↓) | `0.31738` | `0.600` | **+47.10%** | +47.32% |
| `moving_dssim` (↓) | `0.01833` | `0.0425` | **+56.88%** | +55.19% |
| `heldout_proj_nrmse_pct` (%, ↓) | `0.46310` | `0.600` | **+22.82%** | +13.25% (`R06`: `0.659/0.760`) |
| `tracking_mm` (mm, ↓) | `0.18924` | `0.233` | **+18.78%** | +21.90% |
| `preview_peak5` (↓) | `0.00681` | `0.00957` | **+28.81%** | +25.35% |
| `jac_det_mae` (↓) | `0.00519` | `0.00645` | **+19.46%** | +9.95% (`R08`: `0.00671/0.00745`) |

All 6 pooled continuous metrics meet `>= 15%` fair oracle headroom (`+18.78%` to `+56.88%`), and seed-0 repeatability passes by orders of magnitude (`panel_mono_diff=0.0`, `mean_disp_change=4.16e-7 <= 0.008`, `mean_det_change=1.85e-6 <= 0.012`, `vol_rmse_e3_t037=0.00083 <= 0.65`).

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Cone-Beam Projection, Ray-Marching, Tag Projection & `preview_peak5` Sign Consistency**:
   - Verified `cbct4d/dataset/cameras.py` (`offDetectorY = -offDetector[1]`), `cbct4d/utils/graphics_utils.py` (`getProjectionMatrix`), `CONTRACT.md` §2.1 / §4.0 / §5.2, and `tests/clinical_phantoms.py` (`render_clean_projection_raymarch`, alternating-arm `qu = dsd*(X/Z) - ou`, `qv = dsd*(Y/Z) + ov`, and `compute_preview_peak5` sampling at `(v + dv_shift/dv, u - du_shift/du)`). All four sign conventions are mathematically exact and mutually consistent.
2. **FFD Clamped-Boundary & Exact-Endpoint Semantics (`tests/verify_all.py` `F1_ffd_operator`)**:
   - Verified `strictly_oob = (p_raw < 1.0) | (p_raw > hi)` matches `CONTRACT.md` §3.1 ("exactly equal clamp endpoints use the interior derivative; only a raw coordinate strictly outside that interval zeros the displacement derivative column"). Exact-endpoint test points use `float32`-safe representation (`np.nextafter` for non-dyadic grids and exact `omin_f32` for dyadic grids), avoiding float32-vs-float64 rounding boundary flakiness. All numerical tolerances (`1e-4`, `5e-4`, `2e-4`, `5e-3`) match `CONTRACT.md` §5.1 verbatim.
3. **Protocol Override Precedence & Mass-Conserving Opacity Gradients (`tests/clinical_phantoms.py` & `F2_gaussian_transport`)**:
   - Verified `compute_protocol_limits` applies `base -> half-fan -> short-arc -> high-lag` overrides in exact `CONTRACT.md` §5.2 order with exact short-arc scaling `0.265 * 47.0 / (N_t - 1)`.
   - Verified `F2_gaussian_transport` tests 128 Gaussians, single CUDA backend call per fine render/query path, `rel_a <= 1e-4`, linearly spaced `[0.25, 1.25]` weighted opacity gradient norm error `<= 1e-3`, canonical `query(None)` peak check, covariance-path agreement `< 1e-4`, and joint loss nonzero finite gradients across all 6 parameter tensors — exact 1:1 match with `CONTRACT.md` §5.1.

---

## 7. Final Decision

Zero defects found across provenance grounding, anonymity, real-BME-systems authenticity, fairness, anti-shortcut discrimination, and Harbor 0.28.0 oracle/nop receipts. Approved as **`ready_for_luna`** with score **`96`**.
