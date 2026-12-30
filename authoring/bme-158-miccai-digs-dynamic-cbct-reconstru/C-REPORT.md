# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-158-miccai-digs-dynamic-cbct-reconstru`

**Verdict**: **APPROVED (`ready_for_luna`)**  
**Audit Score**: **95 / 100**  
**Real Defects**: **0**  
**Round**: 1 (`T02_BIIP_TECH`, stack: `imaging-gpu`, `linux/arm64` DGX Spark)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (Iron Law)
- **Publication Year**: `pub_year = 2025` (MICCAI 2025, `arXiv:2506.22280v1`) — **PASS**.
- **Full-Text Paper Artifacts on Disk**:
  - `paper.pdf`: Valid 11-page PDF 1.5 (`1,243,879` bytes, verified via `pdfinfo`).
  - `paper.txt`: `26,989` bytes (`>= 14,000` chars threshold) — **PASS**.
- **Official Upstream Repository Grounding**:
  - `upstream-repo/` exists with exact pinned commit SHA `575539cdb5b36592a2f1a26dceabebb723b02996` matching `seed_spec.json` and `PROVENANCE.md` (`https://github.com/yuliang-huang/digs`).
  - `PROVENANCE.md` explicitly maps Paper Sec. 3.1–3.3 & Sec. 4–5 (Eqs. 1–11) to upstream files (`digs/submodules/xray-gaussian-rasterization-voxelization/`, `digs/gaussian/{gaussian_model.py,render_query.py}`, `digs/dataset/{cameras.py,dataset_readers.py}`, `digs/utils/`) and clearly delineates Round 1 benchmark extensions (causal flat-panel telemetry, dual-lag, scatter, spectral mixture).
  - **Critical-Path Integration**: Real upstream CUDA kernels (`GaussianRasterizer` with `deformJacobians` and `GaussianVoxelizer`) and `cbct4d` camera/Gaussian utilities are compiled natively for `sm_121` and actively enforced via runtime instrumentation (`worker_runner.py` verifies `GaussianRasterizer.forward(..., deformJacobians)` on CUDA; `run_verifier.py` verifies `FFD.forward` rank-4 calls + zero-lattice counterfactual; `standalone-bypass` fails `0.0`). — **PASS**.

## 2. Day-1 Anonymity, Hygiene & Public Boundary Integrity
- **Agent-Visible Leak Scan** (`instruction.md`, `task.toml`, `environment/**`):
  - Zero paper titles, acronym `DIGS`, author names (`Yuliang Huang`, `Imraj Singh`, `Thomas Joyce`, `Kris Thielemans`, `Jamie McClelland`), institutions/affiliations (`UCL`, `Hawkes`, `Elekta`), venue (`MICCAI`), DOIs, `arXiv:2506.22280`, or GitHub/GitLab URLs.
  - Note: `CONTRACT.md` uses the generic domain phrase "deformation-informed 4D Gaussian splatting" without acronym, title, venue, or citation; CUDA extension headers retain only generic non-identifying `LICENSE.md` boilerplate.
- **Local Environment / Mirror Leak Scan** (entire `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/`):
  - Zero occurrences of local usernames, hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) — **CLEAN**.
- **Manifest & `task.toml` Hygiene**:
  - All 56 public files match their SHA-256 digests in `PUBLIC-HANDOFF.md` (`ALL_PUBLIC_SHA256_OK`).
  - `task.toml` sets `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 1`, `verifier.timeout_sec = 1800.0`, `agent.timeout_sec = 3600.0`, and contains **no** `[verifier.environment]`. — **PASS**.

## 3. Real-BME-Systems Authenticity Gate
- **Domain Authenticity**: Genuine GPU-accelerated 4D dynamic cone-beam CT reconstruction coupling:
  1. Causal online flat-panel calibration (`cbct4d.panel.PanelStream`: optical flex telemetry with outlier channels, incident flux monitors with gain jumps, dual-component persistence lag with resets/holds, separable scatter deconvolution, bichromatic beam-hardening inversion, defect/stripe handling);
  2. Differentiable 3D uniform cubic B-spline FFD (`cbct4d.ffd.FFD`) with exact analytical spatial Jacobian $\mathbf{K} = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}$ and CUDA autograd support;
  3. Deformation-informed 4D Gaussian splatting ($\boldsymbol{\mu}_{n,t} = \mathbf{D}(\boldsymbol{\mu}_{n,0}, t)$, $\boldsymbol{\Sigma}_{n,t} = \mathbf{K}\boldsymbol{\Sigma}_{n,0}\mathbf{K}^T$) compiled and executed on NVIDIA GB10 via the upstream CUDA `xray_gaussian_rasterization_voxelization` extension.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, installs `libglm-dev`, builds the CUDA extension with `TORCH_CUDA_ARCH_LIST="12.1"`, keeps default `root` user intact, and runs 100% offline.
  - `environment/docker-compose.yaml` uses the standard GPU reservation template (`driver: nvidia`, `count: 1`, `capabilities: [gpu]`).
  - Measured combined resource footprint in Harbor oracle run: `worker_peak_rss = 2.183 GiB`, `worker_peak_cuda = 0.108 GiB`, `eval_peak_cuda = 0.108 GiB`, combined = **`2.291 GiB <= 3.000 GiB`** (`<= 2.0 GiB` per CUDA budget). — **PASS**.

## 4. Anti-Shortcut, Fairness & Discrimination Gate
- **No Solution Leakage / No Cheating**:
  - `CONTRACT.md` specifies physical forward laws, coordinate/unit conventions, exact FFD mathematical semantics, API contracts, and scoring thresholds without leaking solver recipes (FBP seeding, rank-4 temporal spline init, multi-stage training schedule, adaptive densify/prune, LOO consensus, Newton/fixed-point inversion details).
  - Audited all 756 lines of `solution/solve.sh`: zero `/tests/` references, zero hardcoded scan IDs, authentic CUDA reconstruction and calibration.
- **Fairness & Oracle Headroom**:
  - All 6 pooled continuous metrics in Role B's independent verifier achieve `>= 15%` oracle headroom:
    - `vol_rmse_e3`: `0.8673` vs `1.72` (**+49.57%**)
    - `moving_dssim`: `0.1350` vs `0.171` (**+21.04%**)
    - `heldout_proj_nrmse_pct`: `1.0004%` vs `1.71%` (**+41.49%**)
    - `tracking_mm`: `1.6852` vs `2.04` (**+17.39%**)
    - `preview_mae`: `0.00845` vs `0.01365` (**+38.09%**)
    - `jac_det_mae`: `0.02014` vs `0.0445` (**+54.75%**)
  - Cross-checked against Role A's 6 multi-population suites (`dev`, `independent`, `confirmation`, `validation`, `blind`, `holdout`), where all 12 pooled + worst-scan margins fall in `15.01%–27.88%`.
- **Discrimination Controls & Round 0 Winner Failure**:
  - Role B verified 4 controls against the frozen `tests/` suite: `nop` (`1/19`, `0.0`), `standalone-bypass` (`5/19`, `0.0`), `decoupled-static-naive` (`5/19`, `0.0`), and `strong-competent-baseline` (`ctrl4`, `5/19`, `0.0` — fails all 6 clinical families / 12 scans on `heldout_proj_nrmse_pct` [`3.682%` vs `1.71%`] and 8/12 scans + pooled mean on `moving_dssim` [`0.2339` vs `0.171`], plus `repeatability_seed0`).
  - Round 0 winning strategy (`a-controls/r0_winner/`, trial `bme-158-miccai-digs-dynamic-cbct__iRdJbTV`) was recovered and verified to fail `0.0` across all 12 regimes in `A-REPORT.md` (both structurally for lacking `PanelStream` and physically with `vol_rmse_e3=4.08`, `moving_dssim=0.453`, `heldout_proj_nrmse_pct=14.12%`, `tracking_mm=5.46 mm`, `jac_det_mae=0.116`); it also structurally fails Role B's verifier (`0.0`) because `cbct4d/panel.py` raises `NotImplementedError`. — **PASS**.

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks
- **Verified Native Harbor 0.28.0 Receipts** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`):
  - **Oracle** (`bme-158-miccai-digs-dynamic-cbct-reconstru-oracle/bme-158-miccai-digs-dynamic-cbct__Gb3hrh6`): `verifier/reward.txt = 1.0`, `result.json` has `exception_info: null`, `verifier/results.json` confirms `19/19` passed across all 10 families (all 6 clinical regimes + unit/integration + causality + pooled dual-lock + repeatability/resources), verifier runtime `235.9s` (`7.6x` under `1800s` timeout).
  - **Nop** (`bme-158-miccai-digs-dynamic-cbct-reconstru-nop/bme-158-miccai-digs-dynamic-cbct__Ncymxwy`): `verifier/reward.txt = 0.0`, `result.json` has `exception_info: null`, `verifier/results.json` confirms `1/19` passed (`18/19` failed cleanly).
- **Direct Code-Level Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **`preview_mae` bilinear coordinate signs & borders** (`tests/run_verifier.py:165-198`, `tests/phantom_sim.py:864-866`, `cbct4d/dataset/cameras.py:62-63`): Confirmed `offDetectorY` negation in `Camera` matches `yc_zc = ((vv + 0.5 - H/2)*dv - off_v)/DSD` in `raycast_volume_clean`, and nominal registration sampling at `(v + d_v/dv, u - d_u/du)` with nearest-edge clamping and `[4:-4, 4:-4]` border exclusion matches `CONTRACT.md` §5.2 exactly.
  2. **Two-stage lag, separable scatter kernel & spectral mixture** (`tests/phantom_sim.py:900-1102`): Confirmed 9-tap separable weights $\propto e^{-i^2/8}$ with `np.pad(..., mode="reflect")` (endpoint-non-repeating mirror), exact two-stage lag recursion with `retain[0, 1] = 1.0` hold case and `retain = 0.0` reset cases, and post-lag invalid pixel corruption match `CONTRACT.md` §4.1 exactly.
  3. **Moving-ROI 3D SSIM, half-fan ceiling, diffeomorphic safety & zero-lattice anti-bypass** (`tests/run_verifier.py:201-225, 867-895, 1113-1185`): Confirmed axial `5x5` Gaussian (`sigma=1.5`, pad `2`, unmasked moments, $L = \max_{\Omega_{\text{mov}}} \phi^{\text{gt}}_t$), half-fan `2.10` trigger (`max(|offDetector[0]|) > 0.20 * nDetector[0] * dDetector[0]`), `det(K) in [0.30, 2.50]` & `0.0%` folding across all required query sets, and zero-lattice counterfactual tolerance `<= 1e-5` match `CONTRACT.md` §5.1–§5.3 exactly.

## Non-Blocking Observations
1. Role B's worst-scan `moving_dssim` margin on `scan_09_lowdose_heavy_lag_stripes` is `+6.75%` (`0.1930` vs `0.207`), while pooled `moving_dssim` margin is `+21.04%` and all other 5 worst-scan margins exceed `+23%`; acceptable given independent simulator variance against frozen contract limits.
2. Role B did not add a separate `b-controls` entry for `r0_winner` (already proven `0.0` across all 12 scans in `A-REPORT.md` and structurally unable to pass Role B's `PanelStream` replay).

**Final Decision**: Approve `ready_for_luna` (score `95`, `0` real defects).
