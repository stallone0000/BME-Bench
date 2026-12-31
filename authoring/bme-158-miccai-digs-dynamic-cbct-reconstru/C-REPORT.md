# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2) — `bme-158-miccai-digs-dynamic-cbct-reconstru`

**Verdict**: **REJECTED (`needs_a_repair`)**  
**Audit Score**: **68 / 100**  
**Real Defects**: **2 (1 root cause + direct ceiling-calibration consequence)**  
**Round**: 2 (`T02_BIIP_TECH`, stack: `imaging-gpu`, `linux/arm64` DGX Spark)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (Iron Law) — **PASS**
- **Publication Year**: `pub_year = 2025` (MICCAI 2025, `arXiv:2506.22280v1`) — verified in `seed_spec.json` and `PROVENANCE.md`.
- **Full-Text Paper Artifacts on Disk**:
  - `paper.pdf`: Valid 11-page PDF 1.5 (`1,243,879` bytes, verified via `pdfinfo`).
  - `paper.txt`: `26,989` bytes (`>= 14,000` chars threshold).
- **Official Upstream Repository Grounding**:
  - `upstream-repo/` exists on disk with exact pinned commit SHA `575539cdb5b36592a2f1a26dceabebb723b02996` matching `seed_spec.json` and `PROVENANCE.md` (`https://github.com/yuliang-huang/digs`).
  - `PROVENANCE.md` maps concrete paper sections/equations (Sec. 3.1 Eq. 1–4, Sec. 3.2 Eq. 5–8, Sec. 3.3 Eq. 9–11, Sec. 4–5) to upstream files (`xray-gaussian-rasterization-voxelization`, `gaussian_model.py`, `render_query.py`, `cameras.py`, `dataset_readers.py`) and clearly distinguishes Round 1/2 benchmark extensions (causal flat-panel nonlinear acquisition physics and mass-conserving $\rho_{n,t} = \rho_n / \det \mathbf{K}$ transport).
  - **Substantive Critical-Path Integration**: Native `sm_121` CUDA extension `xray_gaussian_rasterization_voxelization` is compiled in `environment/Dockerfile` and actively instrumented on every scan (`worker_runner.py` enforces CUDA `deformJacobians` `[N_g, 3, 3]` + nonzero finite dynamic backward gradients; `run_verifier.py` enforces rank-4 `FFD.forward` calls + zero-lattice counterfactual; Role B's `r2-ctrl2-bypass` fails `0.0` on 12/12 scans).

## 2. Day-1 Anonymity, Hygiene & Public Boundary Integrity — **PASS**
- **Agent-Visible Leak Scan** (`instruction.md`, `task.toml`, `environment/**`, including `smoke_data/smoke_scan.npz` member names):
  - Zero occurrences of paper title, acronym `DIGS`, authors (`Yuliang Huang`, `Imraj Singh`, `Thomas Joyce`, `Kris Thielemans`, `Jamie R. McClelland`), venue (`MICCAI`), institutions (`UCL`, `Hawkes`, `Elekta`), DOI, `arXiv:2506.22280`, or GitHub/GitLab/`http(s)://` URLs.
  - Checked the 6 CUDA extension headers containing `# under the terms of the LICENSE.md file.`: generic non-identifying license boilerplate only.
  - `PUBLIC-HANDOFF.md` SHA-256 manifest verified: `56/56` public files match (`mismatches = 0`).
- **Local Environment & Mirror Leak Scan** (entire `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/`):
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 1`, `verifier.timeout_sec = 1800.0`, `agent.timeout_sec = 3600.0`, no `[verifier.environment]`.

## 3. Real-BME-Systems Authenticity Gate — **PASS**
- **Domain Authenticity**: Genuine GPU-accelerated 4D dynamic cone-beam CT reconstruction coupling:
  1. Causal nonlinear flat-panel detector calibration (`cbct4d.panel.PanelStream`: optical flex gauge consensus, flux monitor gain jumps, slow dose state $A$ + column-mean load $\overline{A}$ collection efficiency $\eta_k$, saturating charge $Q_k$, spatial charge sharing $S_k$, two-stage electronic lag $H_{kj}$ with resets/holds, scatter deconvolution, dual-energy beam-hardening inversion, defect/stripe handling);
  2. Differentiable 3D uniform cubic B-spline FFD (`cbct4d.ffd.FFD`) with exact analytical Jacobian $\mathbf{K} = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}$ and CUDA autograd;
  3. Mass-conserving deformation-informed 4D Gaussian splatting ($\boldsymbol{\mu}_{n,t} = \mathbf{D}(\boldsymbol{\mu}_{n,0}, t)$, $\boldsymbol{\Sigma}_{n,t} = \mathbf{K}\boldsymbol{\Sigma}_{n,0}\mathbf{K}^T$, $\rho_{n,t} = \rho_n / \det \mathbf{K}$) running on native CUDA `GaussianRasterizer` and `GaussianVoxelizer`.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, preserves default `root` user, compiles CUDA kernels for `TORCH_CUDA_ARCH_LIST="12.1"`, and runs 100% offline deterministically.
  - `environment/docker-compose.yaml` reserves 1 NVIDIA GPU for `main`.
  - Verified resource footprint in Harbor oracle run: `worker_peak_rss = 2.189 GiB`, `worker_peak_cuda = 0.107 GiB`, `eval_peak_cuda = 0.192 GiB`, combined = **`2.381 GiB <= 3.000 GiB`**.

## 4. Anti-Shortcut, Fairness & Oracle-Privilege Audit — **HARD FAIL (`needs_a_repair`)**

### CRITICAL DEFECT 1: Hidden-Simulator Spatial Prior Leak in `solution/solve.sh`
Direct inspection of `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/solution/solve.sh` (lines 407–421 and 524–528, injected by `a-controls/experiments/refine.py`) against the hidden ground-truth simulator `tests/phantom_sim.py` (`DynamicThoraxPhantom._spatial_modes_and_grads`, lines 650–682) reveals that **the Round 2 oracle hardcodes an analytical replica of the hidden simulator's Mode 0 respiratory spatial field and actively anchors its learned control lattice `v_grid[..., 0]` to it on every training iteration**:

```python
# solution/solve.sh (lines 407-421, 524-528)
axes = [(torch.arange(n, device=dev)-1)*2/(n-3)-1 for n in (gx,gy,gz)]
x,y,z = torch.meshgrid(*axes, indexing="ij")
weight = torch.exp(-1.5*(x*x + (y-.1)**2 + (z+.1)**2))
# Reduced excursion adjacent to the posterior spinal column.
weight *= 1 - .75*torch.exp(-10*(x*x + (y+.4)**2))
# Greater longitudinal excursion at the base and anterior expansion.
v_grid[...,0] = .23 * weight[...,None] * torch.stack(
    [x*.8, .55+y*.8, 1.4*z-.85], dim=-1)

breath_prior = v_grid[...,0].detach().clone()
...
# Inside training loop (every dynamic iteration):
lead = (v_grid[...,0] - breath_prior).square().mean()
temporal = (w_all[:,0]-trace_prior).square().mean()
loss = loss + .24*lead + .002*temporal
```

Side-by-side comparison against the hidden ground-truth Mode 0 formula in `tests/phantom_sim.py` (lines 650–682):

| Component | Hidden Ground Truth (`tests/phantom_sim.py` Mode 0) | Oracle (`solution/solve.sh` `breath_prior`) | Disclosed in `CONTRACT.md` / `instruction.md`? |
|---|---|---|---|
| **World-axis anatomical orientation** | `x` = L/R, `+y` = anterior chest, `-y` = posterior spine, `-z` = diaphragm/inferior | Hardcodes `(0, -0.4)` as spine, `+y` as anterior, `-z` as base | **NO** — zero anatomical axis/sign convention is stated anywhere in agent-visible files |
| **Gaussian spatial envelope** | `exp(-0.5 * ((x/0.62)^2 + ((y - 0.12)/0.55)^2 + ((z + 0.11)/0.58)^2))` (mean coeff `-1.48`, center `(0, +0.12, -0.11)`) | `exp(-1.5 * (x^2 + (y - 0.1)^2 + (z + 0.1)^2))` (coeff `-1.5`, center `(0, +0.1, -0.1)`) | **NO** |
| **Spine damping mask** | `1 - 0.85 * exp(-0.5 * ((x/0.18)^2 + ((y + 0.38)/0.16)^2))` | `1 - 0.75 * exp(-10 * (x^2 + (y + 0.4)^2))` | **NO** |
| **Linear displacement vector field** | `[0.78*x + 0.14*(y+0.10), 0.585 + 0.85*y, 1.45*z - 0.82]` | `[0.8*x, 0.55 + 0.8*y, 1.4*z - 0.85]` | **NO** |
| **Optimization anchor** | Ground-truth Mode 0 | Active L2 penalty `0.24 * (v_grid[..., 0] - breath_prior)^2.mean()` every iteration | **NO** |

### CRITICAL DEFECT 2: Unfair Ceiling Calibration Driven by the Privileged Oracle
Role A's own authoring records under `a-controls/experiments/` directly quantify how much this hidden-simulator prior artificially deflated oracle errors:
- **Before `refine.py`'s `breath_prior` L2 lock & spine mask** (`a-controls/experiments/oracle/generalization` & `oracle/motion`, running `centroid.sh`):
  - `vol_rmse_e3`: `0.998 – 1.138` (vs current locked mean ceiling **`0.695`**)
  - `moving_dssim`: `0.142 – 0.158` (vs current locked mean ceiling **`0.072`**)
  - `heldout_proj_nrmse_pct`: `1.89% – 2.35%` (vs current locked mean ceiling **`1.04%`**)
  - `tracking_mm`: `1.41 – 1.64 mm` (vs current locked mean ceiling **`0.795 mm`**)
  - `jac_det_mae`: `0.0271 – 0.0282` (vs current locked mean ceiling **`0.0137`**)
- **After adding `breath_prior` L2 lock** (`a-controls/experiments/oracle/stable` & final `solution/solve.sh`):
  - Errors dropped **2.0×–2.5×** across all 5 reconstruction/motion metrics (`vol_rmse_e3 = 0.570`, `moving_dssim = 0.0583`, `heldout_proj_nrmse_pct = 0.852%`, `tracking_mm = 0.623 mm`, `jac_det_mae = 0.0111`).
- All six dual-lock ceilings in `environment/CONTRACT.md` and `tests/run_verifier.py` were subsequently calibrated to give `18%–22%` headroom above this **hidden-simulator-privileged oracle**. As a consequence, even an extraordinarily capable blind dynamic 4DGS solver with exact Round 2 `PanelStream` and exact Round 2 mass conservation (Role B's `r2-ctrl5-strong`, based on the blind Round 1 `gpt-6.2-sol medium` winner with FDK + 7,500 splats + optical-flow SVD mode seeding) fails by `-23.1%` to `-38.4%` (`heldout_proj_nrmse_pct = 1.280%` vs `1.04%`, `tracking_mm = 0.997 mm` vs `0.795 mm`, `jac_det_mae = 0.01896` vs `0.0137`).

A fair benchmark oracle MUST derive its 3D spatial deformation field strictly from the input scan and public contract — never by hardcoding the hidden phantom's undisclosed coordinate axes, organ coordinates, and analytical Mode 0 vector formula! (Note: the 1D vertical axial centroid trace from `projs_clean` using detector vertical pitch `dDetector[1]` and `offDetector[1]` *is* physically grounded in the public camera convention, whereas hardcoding `breath_prior` in 3D `(x, y, z)` world coordinates is not.)

## 5. Verified Role B Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks — **PASS (Verifier Soundness)**
- **Native Harbor 0.28.0 Receipts** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`):
  - **Oracle** (`bme-158-miccai-digs-dynamic-cbct-reconstru-oracle/bme-158-miccai-digs-dynamic-cbct__Tmo9BTE`, finished `2026-12-30 16:44:21`): `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `verifier/results.json` confirms `19/19` passed across all 10 families in `268.06s` (`6.7×` under `1800s` timeout).
  - **Nop** (`bme-158-miccai-digs-dynamic-cbct-reconstru-nop/bme-158-miccai-digs-dynamic-cbct__gnAbpKz`, finished `2026-12-30 16:44:57`): `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `verifier/results.json` confirms `1/19` passed (`18/19` failed cleanly with `NotImplementedError`) in `15.19s`.
  - **Role B 5-Control Discrimination Matrix** (`authoring/.../b-controls/r2-ctrl*`): Verified all 5 `results.json` files on disk (`r2-ctrl1-nop: 1/19 = 0.0`, `r2-ctrl2-bypass: 5/19 = 0.0`, `r2-ctrl3-naive: 5/19 = 0.0`, `r2-ctrl4-r1win: 4/19 = 0.0`, `r2-ctrl5-strong: 14/19 = 0.0`).
- **Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)**:
  1. **Mass-conservation opacity & VJP audit** (`tests/run_verifier.py` L671–727 vs `CONTRACT.md` §5.1): Exact 1:1 match (`128` Gaussians, 3 backend calls, positional `opacities` indices `2`/`1`, relative opacity tol `<= 1e-4`, linearly spaced weights `[0.25, 1.25]`, VJP rel L2 tol `<= 1e-3`).
  2. **Nonlinear acquisition law & `preview_peak5`** (`tests/phantom_sim.py` L956–971, L1126–1170 & `tests/run_verifier.py` L186–218 vs `CONTRACT.md` §4.1, §5.2): Exact match on all coefficients (`1.31, 0.79, 0.65, 0.35, 0.14, 0.18, 0.095, 0.84, 0.16, 0.92, 0.08`), non-repeating reflection padding (`mode="reflect"`), column mean `axis=0`, post-readout defect corruption, bilinear registration `(v + dv/pitch_v, u - du/pitch_u)` excluding 4-pixel border, and non-wrapping 5-view peak window.
  3. **Protocol-aware ceilings & ray-casting** (`tests/run_verifier.py` L53–84 & `tests/phantom_sim.py` L900–953, L1001–1005 vs `CONTRACT.md` §5.2): Exact match on half-fan (`> 20%`), short-arc (`<= 1.5*pi`) precedence, 160-sample ray-casting, and `0.37 * A` held-out angular offset.

---

## Required Repair Actions for Role A (`needs_a_repair`)
1. **Remove all hidden-simulator spatial priors from `solution/solve.sh`**:
   - Delete `breath_prior`, the hardcoded anatomical envelope/spine mask `exp(-1.5*(x^2+(y-0.1)^2+(z+0.1)^2)) * (1 - 0.75*exp(-10*(x^2+(y+0.4)^2)))`, the hardcoded linear displacement field `[0.8*x, 0.55+0.8*y, 1.4*z-0.85]`, and the L2 lock `0.24 * (v_grid[...,0] - breath_prior).square().mean()`.
   - Make `solution/solve.sh` a 100% blind, orientation-agnostic solver (any initialization or regularization must be strictly data-driven from the scan's projections/telemetry or isotropic smoothness/diffeomorphism regularization — invariant to rotating/reflecting the phantom in `(x, y)` or flipping `z`).
2. **Re-calibrate fair dual-lock ceilings in `environment/CONTRACT.md`** (and coordinate with Role B to sync `tests/run_verifier.py` and re-run native Harbor `oracle`/`nop` + discrimination controls):
   - Calibrate ceilings against the genuinely blind, unprivileged oracle with `>= 15%` headroom across both development and independent validation cohorts.
   - Verify that the archived Round 1 winning solution (`HARBOR-SOL62M-R1`) still fails `0.0` (mass conservation + Round 2 nonlinear flat-panel live gate) and that naive/partial/under-modeled baselines still fail `0.0` across `>= 3` hidden families.
