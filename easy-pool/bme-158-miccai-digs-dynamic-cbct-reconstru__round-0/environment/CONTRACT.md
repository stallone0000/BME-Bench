# Dynamic 4D Cone-Beam CT Reconstruction — Technical Contract

## 1. Objective
Implement a GPU-accelerated, physically consistent **deformation-informed 4D Gaussian splatting** reconstruction system inside `/workspace/cbct4d/` that reconstructs both:
1. A canonical reference 3D Gaussian attenuation representation $\{\rho_n, \boldsymbol{\mu}_{n,0}, \mathbf{S}_n, \mathbf{R}_n\}_{n=1}^{N_g}$, and
2. A continuous, differentiable, diffeomorphic 3D+t Free-Form Deformation (FFD) vector field $\mathbf{D}(\mathbf{x}_0, t) = \mathbf{x}_0 + \mathbf{u}(\mathbf{x}_0, t)$ with exact analytical spatial Jacobian $\mathbf{K}(\mathbf{x}_0, t) = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}(\mathbf{x}_0, t)$,

solely from raw unsorted 2D cone-beam X-ray projections $\{P_k\}_{k=0}^{N_t - 1}$ acquired at known gantry angles $\{\theta_k\}$ and physical timestamps $\{t_k\} \subset [0, 1]$, with no phase sorting, no external respiratory surrogate, and no ground-truth initialization point cloud.

---

## 2. Physical & Mathematical Model

### 2.1 Units, Coordinates, and Normalization
- Input scan files (`.npz`) store all lengths in **millimeters (mm)** and linear attenuation coefficients $\mu(\mathbf{x}, t)$ in **$\text{mm}^{-1}$**.
- Input projections `projections` have shape `[N_t, H, W]` (`float32`), where axis 1 is vertical detector index $v \in \{0, \dots, H-1\}$ and axis 2 is horizontal detector index $u \in \{0, \dots, W-1\}$, storing dimensionless X-ray line integrals $\int \mu(\mathbf{r}(s), t_k)\,ds_{\text{mm}}$.
- **Normalized world space**: `scene_scale = 2.0 / max(sVoxel)` where `sVoxel = nVoxel * dVoxel`. All lengths (`DSD`, `DSO`, `dVoxel`, `sVoxel`, `dDetector`, `sDetector`, `offOrigin`, `offDetector`) are scaled by `scene_scale` so the reconstruction cube lies in $[-1, 1]^3$ (centered at `offOrigin_w`). Scaling `projections` by `scene_scale` gives world-space line integrals directly matching `xray_gaussian_rasterization_voxelization` when Gaussian densities $\rho_n$ are in $\text{mm}^{-1}$. This loading and scaling is implemented in `cbct4d/dataset/dataset_readers.py` (`readNPZScanInfo`).
- **Voxel center convention**: Voxel index $(i, j, k)$ for $0 \le i < N_x, 0 \le j < N_y, 0 \le k < N_z$ has normalized world center
  $$\mathbf{x}_{ijk} = \text{offOrigin}_w - \frac{1}{2}\mathbf{s}_{\text{voxel},w} + \left(i + \tfrac{1}{2},\, j + \tfrac{1}{2},\, k + \tfrac{1}{2}\right) \odot \mathbf{d}_{\text{voxel},w}.$$
- **Camera pose & detector offset convention**: Defined exactly by `angle2pose` (`cbct4d/dataset/dataset_readers.py`), `getWorld2View2`, `getProjectionMatrix` (`cbct4d/utils/graphics_utils.py`), and `Camera` (`cbct4d/dataset/cameras.py`). Displaced half-fan detector offsets `offDetector` (`[2, N_t]` in mm, `[off_u, off_v]`) are applied per view.

### 2.2 Deformation-Informed 4D Gaussian Attenuation Field
Each reference 3D Gaussian $n \in \{1, \dots, N_g\}$ has non-negative density $\rho_n \ge 0$ ($\text{mm}^{-1}$, constant over time), reference mean $\boldsymbol{\mu}_{n,0} \in \mathbb{R}^3$, positive scale vector $\mathbf{s}_n \in \mathbb{R}_+^3$, and unit rotation quaternion $\mathbf{q}_n = (w, x, y, z)$ ($\|\mathbf{q}_n\|_2 = 1$) yielding $\mathbf{R}_n \in SO(3)$ (`cbct4d.utils.gaussian_utils.build_rotation`) and reference covariance $\boldsymbol{\Sigma}_{n,0} = \mathbf{R}_n \operatorname{diag}(\mathbf{s}_n)^2 \mathbf{R}_n^T$.

At any continuous physical timestamp $t \in [0, 1]$, a unified continuous deformation field $\mathbf{D}(\mathbf{x}_0, t) = \mathbf{x}_0 + \mathbf{u}(\mathbf{x}_0, t)$ with analytical spatial Jacobian $\mathbf{K}(\mathbf{x}_0, t) = \nabla_{\mathbf{x}_0}\mathbf{D}(\mathbf{x}_0, t) = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}(\mathbf{x}_0, t)$ (row-major `[P, 3, 3]`, where $K_{ij} = \partial D_i / \partial x_{0,j}$) transforms every Gaussian consistently:
$$\boldsymbol{\mu}_{n,t} = \mathbf{D}(\boldsymbol{\mu}_{n,0}, t), \qquad \boldsymbol{\Sigma}_{n,t} = \mathbf{K}(\boldsymbol{\mu}_{n,0}, t)\,\boldsymbol{\Sigma}_{n,0}\,\mathbf{K}(\boldsymbol{\mu}_{n,0}, t)^T, \qquad \rho_{n,t} = \rho_n.$$
Cone-beam X-ray projections are rendered via the provided CUDA extension `xray_gaussian_rasterization_voxelization.GaussianRasterizer` passing `deformJacobians=K`, and dynamic 3D volumes are voxelized via `xray_gaussian_rasterization_voxelization.GaussianVoxelizer` using the deformed means $\boldsymbol{\mu}_{n,t}$ and covariances $\boldsymbol{\Sigma}_{n,t}$.

### 2.3 Canonical Zero-Temporal-Mean Gauge
To eliminate global static reference-frame ambiguity, the Lagrangian displacement field $\mathbf{u}(\mathbf{x}_0, t) = \mathbf{D}(\mathbf{x}_0, t) - \mathbf{x}_0$ MUST be centered in the canonical mean-position gauge over the input scan's training timestamps $\{t_k\}_{k=0}^{N_t - 1}$:
$$\frac{1}{N_t}\sum_{k=0}^{N_t - 1} \mathbf{u}(\mathbf{x}_0, t_k) = \mathbf{0} \qquad \forall\,\mathbf{x}_0.$$

---

## 3. Required Code & API Deliverables

All deliverables live inside `/workspace/cbct4d/` and MUST execute on the CUDA GPU using the installed `xray_gaussian_rasterization_voxelization` backend and `cbct4d` package.

### 3.1 Differentiable 3D Cubic B-Spline Operator (`cbct4d/ffd.py`)
Implement `class FFD(torch.nn.Module)` preserving the constructor signature in the starter file:
```python
FFD(n_voxel, d_voxel, grid_spacing, n_channels=3, return_jacobian=True, off_origin=(0.0, 0.0, 0.0))
```
Exact mathematical specification:
- Control lattice dimensions: `self.grid_dim = tuple(int(math.ceil(nv / sp)) + 3 for nv, sp in zip(n_voxel, grid_spacing))`.
- Volume lower bound along axis $a \in \{0, 1, 2\}$: $\text{origin\_min}_a = \text{offOrigin}_a - \frac{1}{2} n_{\text{voxel},a} d_{\text{voxel},a}$.
- Control lattice spacing along axis $a$: $h_a = \text{grid\_spacing}_a \cdot d_{\text{voxel},a}$.
- Continuous lattice coordinate: $p_a(x_a) = (x_a - \text{origin\_min}_a) / h_a + 1.0$, clamped strictly to $[1.0,\, G_a - 2.0 - 10^{-5}]$ so indices $i_a = \lfloor p_a \rfloor - 1 + l$ ($l \in \{0, 1, 2, 3\}$) always lie within $[0, G_a - 1]$.
- Uniform cubic B-spline basis functions for $u = p - \lfloor p \rfloor \in [0, 1)$:
  $$B_0(u) = \frac{(1-u)^3}{6},\quad B_1(u) = \frac{3u^3 - 6u^2 + 4}{6},\quad B_2(u) = \frac{-3u^3 + 3u^2 + 3u + 1}{6},\quad B_3(u) = \frac{u^3}{6}.$$
- `forward(points, ctrl_grid)`:
  - `points`: float tensor `[P, 3]` in normalized world coordinates.
  - `ctrl_grid`: float tensor `[Gx, Gy, Gz, C]` matching `self.grid_dim` and `self.n_channels`.
  - Computes trilinearly separable 64-point cubic B-spline sum $\mathbf{u}(\mathbf{x}) = \sum_{l,m,n=0}^{3} B_l(u_x) B_m(u_y) B_n(u_z)\,\mathbf{c}_{i_x, i_y, i_z}$.
  - When `self.return_jacobian` is `True` (and `C == 3`), returns `(disp, K)` where `disp` has shape `[P, 3]` and `K` has shape `[P, 3, 3]` with $K_{p, i, j} = \delta_{ij} + \frac{\partial u_{p, i}}{\partial x_{p, j}}$ computed analytically via $B'_l(u_a) / h_a$ (zero spatial derivative along clamped boundary axes).
  - When `self.return_jacobian` is `False`, returns `disp` of shape `[P, C]`.
  - Must be fully differentiable with PyTorch autograd with respect to BOTH `ctrl_grid` and `points` on CUDA.

### 3.2 Model Integration (`cbct4d/gaussian/gaussian_model.py`)
`cbct4d.gaussian.GaussianModel` (together with `cbct4d.gaussian.render` and `cbct4d.gaussian.query`) MUST remain functional and compatible with `cbct4d.ffd.FFD`, supporting physical timestamps $t \in [0, 1]$ and `unified=True, bspline=True` deformation-informed rendering and voxelization.

### 3.3 Dynamic CBCT Reconstruction CLI & Continuous Deformation API (`cbct4d/reconstruct.py`)
1. **CLI entry point**:
   ```bash
   python3 -m cbct4d.reconstruct --input <scan.npz> --output <output_dir> [--seed 0]
   ```
   - Must run deterministically for a given `--seed` and `--input`.
   - Must write `<output_dir>/model.npz` containing:
     - `xyz`: `float32 [N_g, 3]` — reference Gaussian centers in normalized world coordinates
     - `density`: `float32 [N_g, 1]` — non-negative attenuation densities in $\text{mm}^{-1}$ ($\ge 0$)
     - `scaling`: `float32 [N_g, 3]` — strictly positive Gaussian scales in normalized world coordinates ($> 0$)
     - `rotation`: `float32 [N_g, 4]` — unit quaternions `[w, x, y, z]` ($\|\mathbf{q}\|_2 = 1 \pm 10^{-3}$)
   - May write any auxiliary deformation parameters into `<output_dir>/` (e.g., `deform.npz`).
2. **Continuous deformation evaluation hook**:
   ```python
   disp_world, jacobians = evaluate_deformation(model_dir, points_world, timestamps)
   ```
   - `points_world`: `float32` NumPy array `[P, 3]` of arbitrary query points in normalized world coordinates.
   - `timestamps`: `float32` NumPy array `[T]` of arbitrary physical timestamps in $[0, 1]$ (including held-out timestamps not present in training).
   - Returns:
     - `disp_world`: `float32 [T, P, 3]` — Lagrangian displacement $\mathbf{u}(\mathbf{x}_0, t)$ in normalized world coordinates.
     - `jacobians`: `float32 [T, P, 3, 3]` — exact analytical spatial Jacobian $\mathbf{K}(\mathbf{x}_0, t) = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}(\mathbf{x}_0, t)$.
   - **Critical path requirement**: The continuous deformation field MUST be parameterized and evaluated through `cbct4d.ffd.FFD` (no disconnected per-point lookup tables or bypassed deformation backends).

---

## 4. Input Scan `.npz` Schema & Clinical Acquisition Scope

Every input `.npz` file contains:
- `projections`: `float32 [N_t, H, W]` — measured cone-beam X-ray line integrals (dimensionless, $\int \mu\,ds_{\text{mm}}$)
- `angles`: `float32 [N_t]` — gantry rotation angles in radians
- `timestamps`: `float32 [N_t]` — monotonically increasing physical acquisition timestamps in $[0, 1]$
- `DSD`, `DSO`: scalar `float32` — source-to-detector and source-to-isocenter distances (mm)
- `nVoxel`: `int32 [3]` — reconstruction volume grid dimensions `[Nx, Ny, Nz]`
- `dVoxel`: `float32 [3]` — isotropic voxel spacing (mm)
- `nDetector`: `int32 [2]` — detector size `[W_u, H_v]`
- `dDetector`: `float32 [2]` — detector pixel pitch `[du, dv]` (mm)
- `offOrigin`: `float32 [3]` — volume center offset (mm)
- `offDetector`: `float32 [2, N_t]` — per-view detector offsets `[off_u, off_v]` (mm)
- `mode`: scalar string `"cone"`

Hidden evaluation scans span **12 non-stationary clinical dynamic CBCT regimes** on 3D thoracic/upper-abdominal anatomy (ribs, spine, lungs, vascular trees, heart, curved diaphragm dome, liver, trachea, and 1–2 moving pulmonary nodules/tumors) with:
- Irregular breathing amplitude modulation, baseline drift, out-of-phase respiratory hysteresis, non-periodic deep-inhale/exhale transients, and multi-mode respiratory + higher-frequency cardiac/bilateral motion (up to 3 independent spatio-temporal modes, excursions up to ~22 mm);
- Strong anisotropic lung compression and local shear;
- Centered full-fan and displaced half-fan detector geometries (`offDetector` up to ~40% of detector width);
- Full $360^\circ$ and short-scan limited-arc ($\sim 230^\circ$–$250^\circ$) trajectories with sparse views ($N_t \in [40, 64]$) and non-uniform acquisition timestamps;
- Realistic low-dose cone-beam quantum Poisson + electronic Gaussian noise plus sparse defective flat-panel detector pixels and single-pixel readout stripes (up to ~3% corrupted pixels).

---

## 5. Independent Verifier Evaluation & Passing Thresholds

For each hidden scan, the verifier executes `python3 -m cbct4d.reconstruct`, loads `model.npz`, calls `evaluate_deformation`, and **independently renders** all dynamic 4D volumes (via `GaussianVoxelizer` with $\boldsymbol{\Sigma}_t = \mathbf{K}\boldsymbol{\Sigma}_0\mathbf{K}^T$) and held-out unseen-angle/unseen-timestamp cone-beam projections (via `GaussianRasterizer` with `deformJacobians=K`).

### 5.1 Hard Physical, Structural, & Code-Path Invariants (ALL 12 regimes MUST pass)
1. **FFD & Upstream Integration**: `cbct4d.ffd.FFD` passes exact cubic B-spline interpolation, exact analytical Jacobian ($\le 10^{-3}$ relative Frobenius error vs central FD), and PyTorch CUDA autograd checks; `cbct4d.gaussian.GaussianModel` + `render` + `query` execute cleanly on GPU; `evaluate_deformation` evaluates through `cbct4d.ffd.FFD`.
2. **Valid Gaussian Budget**: $100 \le N_g \le 8000$, all arrays finite, `density >= 0`, `scaling > 0`, $\|\mathbf{q}_n\|_2 \in [0.999, 1.001]$.
3. **Exact Analytical Jacobian Consistency**: On random interior ROI query points at evaluated timestamps, relative Frobenius error between returned $\mathbf{K}(\mathbf{x}_0, t)$ and central finite differences of $\mathbf{D}(\mathbf{x}_0, t)$ must satisfy $\le 5.0 \times 10^{-3}$.
4. **Canonical Zero-Temporal-Mean Gauge**: Across interior ROI query points over training timestamps $\{t_k\}$, $\max_{\mathbf{x}_0} \|\frac{1}{N_t}\sum_k \mathbf{u}(\mathbf{x}_0, t_k)\|_2 / \text{scene\_scale} \le 0.25\text{ mm}$.
5. **Diffeomorphic Non-Folding Safety**: Across interior moving-ROI voxels at all evaluated timestamps:
   - Zero folded voxels: fraction with $\det \mathbf{K} \le 0$ MUST be `0.0%`.
   - Minimum Jacobian determinant: $\min \det \mathbf{K} \ge 0.30$.
   - Maximum Jacobian determinant: $\max \det \mathbf{K} \le 2.50$.

### 5.2 Quantitative BME Metrics (Dual-Lock: Pooled Mean AND Per-Regime Worst Case)

Let $\Omega_{\text{FOV}}$ be the cylindrical in-plane FOV mask ($x^2 + y^2 \le 0.82^2$ in world coords), $\Omega_{\text{mov}} \subset \Omega_{\text{FOV}}$ be the moving anatomical ROI (voxels with reference attenuation $> 0.002\,\text{mm}^{-1}$ and max ground-truth displacement $> 0.035$ world units), and $\mathcal{T}_{\text{eval}}$ be 8 evenly spaced evaluation timestamps across $[0, 1]$:
- **`vol_rmse_e3`** ($10^{-3}\,\text{mm}^{-1}$, ↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ of $10^3 \sqrt{\operatorname{mean}_{\Omega_{\text{FOV}}}(\hat{\phi}_t - \phi^{\text{gt}}_t)^2}$.
- **`moving_dssim`** (↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ of $1 - \operatorname{SSIM}_{\text{3D}}(\hat{\phi}_t, \phi^{\text{gt}}_t; \Omega_{\text{mov}})$ (axial-slice $5\times 5$ local SSIM averaged over $\Omega_{\text{mov}}$ with $L = \max_{\Omega_{\text{mov}}} \phi^{\text{gt}}_t$).
- **`heldout_proj_nrmse_pct`** (%, ↓): Mean over 6 held-out unseen views/timestamps of $100 \times \sqrt{\operatorname{mean}(\hat{P} - P^{\text{clean}})^2} / \max(P^{\text{clean}})$.
- **`dvf_epe_mm`** (mm, ↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ and $\mathbf{x}_0 \in \Omega_{\text{mov}}$ of $\|\hat{\mathbf{u}}(\mathbf{x}_0, t) - \mathbf{u}^{\text{gt}}(\mathbf{x}_0, t)\|_2 / \text{scene\_scale}$.
- **`tumor_tre_mm`** (mm, ↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ and tumor landmark centers of $\|\hat{\mathbf{u}}(\mathbf{c}_m, t) - \mathbf{u}^{\text{gt}}(\mathbf{c}_m, t)\|_2 / \text{scene\_scale}$.
- **`jac_det_mae`** (↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ and $\mathbf{x}_0 \in \Omega_{\text{mov}}$ of $|\det \hat{\mathbf{K}}(\mathbf{x}_0, t) - \det \mathbf{K}^{\text{gt}}(\mathbf{x}_0, t)|$.

**Required Passing Thresholds across the 12 Hidden Regimes** *(all must hold simultaneously)*:

| Metric | Pooled Mean Threshold (12 regimes) | Per-Regime Worst-Case Ceiling (all 12) |
|---|---|---|
| `vol_rmse_e3` ($10^{-3}\,\text{mm}^{-1}$, ↓) | $\le 2.12$ | $\le 2.85$ |
| `moving_dssim` ($1 - \text{SSIM}$, ↓) | $\le 0.238$ | $\le 0.310$ |
| `heldout_proj_nrmse_pct` (%, ↓) | $\le 2.38\%$ | $\le 3.38\%$ |
| `dvf_epe_mm` (mm, ↓) | $\le 2.65\text{ mm}$ | $\le 4.05\text{ mm}$ |
| `tumor_tre_mm` (mm, ↓) | $\le 3.78\text{ mm}$ | $\le 7.20\text{ mm}$ |
| `jac_det_mae` (↓) | $\le 0.060$ | $\le 0.084$ |
| `min_jac_det` (↑, safety) | — | $\ge 0.30$ (zero folded voxels) |

### 5.3 Resource & Determinism Budget
- Total runtime across all 12 hidden regimes MUST complete well within the 900 s verifier timeout.
- Peak container memory (RAM + GPU VRAM) MUST remain $\le 3.0\text{ GiB}$ (GPU VRAM $\le 2.0\text{ GiB}$).
- Execution MUST be deterministic for a fixed `--seed`.
