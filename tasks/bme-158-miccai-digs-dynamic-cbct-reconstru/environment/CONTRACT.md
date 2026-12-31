# Dynamic 4D Cone-Beam CT Reconstruction — Technical Contract

## 1. Objective
Implement GPU reconstruction in `/workspace/cbct4d/`. Estimate both of the following quantities from the same scan.
1. A canonical reference 3D Gaussian attenuation representation $\{\rho_n, \boldsymbol{\mu}_{n,0}, \mathbf{S}_n, \mathbf{R}_n\}_{n=1}^{N_g}$, and
2. A continuous, differentiable, diffeomorphic 3D+t Free-Form Deformation (FFD) vector field $\mathbf{D}(\mathbf{x}_0, t) = \mathbf{x}_0 + \mathbf{u}(\mathbf{x}_0, t)$ with exact analytical spatial Jacobian $\mathbf{K}(\mathbf{x}_0, t) = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}(\mathbf{x}_0, t)$.

Use only chronological, phase-unbinned 2D cone-beam detector measurements and instrument telemetry $\{P_k\}_{k=0}^{N_t - 1}$ acquired at known gantry angles $\{\theta_k\}$ and physical timestamps $\{t_k\} \subset [0, 1]$, with no phase sorting, no external respiratory surrogate, and no ground-truth initialization point cloud. The instrumented test phantom also provides noisy single-view feature localizations on alternating camera arms. They are available to the offline fit only.

---

## 2. Physical & Mathematical Model

### 2.1 Units, Coordinates, and Normalization
- Input scan files (`.npz`) store all lengths in **millimeters (mm)** and linear attenuation coefficients $\mu(\mathbf{x}, t)$ in **$\text{mm}^{-1}$**.
- Input projections `projections` have shape `[N_t, H, W]` (`float32`), where axis 1 is vertical detector index $v \in \{0, \dots, H-1\}$ and axis 2 is horizontal detector index $u \in \{0, \dots, W-1\}$, storing dimensionless raw log readouts as specified in §4. The target monochromatic integrals are $\int \mu(\mathbf{r}(s), t_k)\,ds_{\text{mm}}$.
- **Normalized world space**: `scene_scale = 2.0 / max(sVoxel)` where `sVoxel = nVoxel * dVoxel`. All lengths (`DSD`, `DSO`, `dVoxel`, `sVoxel`, `dDetector`, `sDetector`, `offOrigin`, `offDetector`) are scaled by `scene_scale` so the longest side of the reconstruction box spans two units about `offOrigin_w`. Scaling calibrated monochromatic integrals by `scene_scale` gives world-space line integrals directly matching `xray_gaussian_rasterization_voxelization` when Gaussian densities $\rho_n$ are in $\text{mm}^{-1}$. The reader scales whatever is stored, with no calibration or offset correction, in `cbct4d/dataset/dataset_readers.py` (`readNPZScanInfo`).
- **Voxel center convention**: Voxel index $(i, j, k)$ for $0 \le i < N_x, 0 \le j < N_y, 0 \le k < N_z$ has normalized world center
  $$\mathbf{x}_{ijk} = \text{offOrigin}_w - \frac{1}{2}\mathbf{s}_{\text{voxel},w} + \left(i + \tfrac{1}{2},\, j + \tfrac{1}{2},\, k + \tfrac{1}{2}\right) \odot \mathbf{d}_{\text{voxel},w}.$$
- **Camera pose & detector offset convention**: Defined exactly by `angle2pose` (`cbct4d/dataset/dataset_readers.py`), `getWorld2View2`, `getProjectionMatrix` (`cbct4d/utils/graphics_utils.py`), and `Camera` (`cbct4d/dataset/cameras.py`). The actual training offset is `offDetector[:, k] + shift[k]` in mm. The camera internally negates the vertical component for its projection matrix.

At view $k$ the source is at $\mathrm{DSO}(\cos\theta_k,\sin\theta_k,0)$. Use pixel centers. With corrected offsets $(o_u,o_v)$, the camera ray is proportional to $((u+1/2-W/2)\,du+o_u,(v+1/2-H/2)\,dv-o_v,\mathrm{DSD})$. Rotate the unit ray into world axes with the rotation of `angle2pose`. There is no patient orientation label or prescribed anatomical motion template. Infer the spatial field from the measurements.

### 2.2 Gaussian attenuation under material transport
Each reference 3D Gaussian $n \in \{1, \dots, N_g\}$ has non-negative density $\rho_n \ge 0$ ($\text{mm}^{-1}$, canonical peak), reference mean $\boldsymbol{\mu}_{n,0} \in \mathbb{R}^3$, positive scale vector $\mathbf{s}_n \in \mathbb{R}_+^3$, and unit rotation quaternion $\mathbf{q}_n = (w, x, y, z)$ ($\|\mathbf{q}_n\|_2 = 1$) yielding $\mathbf{R}_n \in SO(3)$ (`cbct4d.utils.gaussian_utils.build_rotation`) and reference covariance $\boldsymbol{\Sigma}_{n,0} = \mathbf{R}_n \operatorname{diag}(\mathbf{s}_n)^2 \mathbf{R}_n^T$.

At any continuous physical timestamp $t \in [0, 1]$, a unified continuous deformation field $\mathbf{D}(\mathbf{x}_0, t) = \mathbf{x}_0 + \mathbf{u}(\mathbf{x}_0, t)$ with analytical spatial Jacobian $\mathbf{K}(\mathbf{x}_0, t) = \nabla_{\mathbf{x}_0}\mathbf{D}(\mathbf{x}_0, t) = \mathbf{I} + \nabla_{\mathbf{x}_0}\mathbf{u}(\mathbf{x}_0, t)$ (row-major `[P, 3, 3]`, where $K_{ij} = \partial D_i / \partial x_{0,j}$) transforms every Gaussian consistently:
$$\boldsymbol{\mu}_{n,t} = \mathbf{D}(\boldsymbol{\mu}_{n,0}, t), \qquad \boldsymbol{\Sigma}_{n,t} = \mathbf{K}(\boldsymbol{\mu}_{n,0}, t)\,\boldsymbol{\Sigma}_{n,0}\,\mathbf{K}(\boldsymbol{\mu}_{n,0}, t)^T, \qquad \rho_{n,t} = \frac{\rho_n}{\det \mathbf K(\boldsymbol\mu_{n,0},t)}.$$

Use a fixed mass attenuation coefficient for a material element. The ideal continuum satisfies
$$\phi_t(\mathbf D(\mathbf x_0,t))\det\mathbf K(\mathbf x_0,t)=\phi_0(\mathbf x_0).$$
For each Gaussian, the integrated attenuation $(2\pi)^{3/2}\rho_{n,t}\sqrt{\det\boldsymbol\Sigma_{n,t}}$ must be time invariant before support truncation. This is a local affine model of mass transport. Discrete voxel sums on a finite grid need not be constant. All dynamic render and volume paths use the transported peak as the backend opacity. Canonical queries use $\rho_n$.
Cone-beam X-ray projections are rendered via the provided CUDA extension `xray_gaussian_rasterization_voxelization.GaussianRasterizer` passing `deformJacobians=K`, and dynamic 3D volumes are voxelized via `xray_gaussian_rasterization_voxelization.GaussianVoxelizer` using the deformed means $\boldsymbol{\mu}_{n,t}$ and covariances $\boldsymbol{\Sigma}_{n,t}$.

### 2.3 Canonical Zero-Temporal-Mean Gauge
To eliminate global static reference-frame ambiguity, the Lagrangian displacement field $\mathbf{u}(\mathbf{x}_0, t) = \mathbf{D}(\mathbf{x}_0, t) - \mathbf{x}_0$ MUST be centered in the canonical mean-position gauge over the input scan's training timestamps $\{t_k\}_{k=0}^{N_t - 1}$:
$$\frac{1}{N_t}\sum_{k=0}^{N_t - 1} \mathbf{u}(\mathbf{x}_0, t_k) = \mathbf{0} \qquad \forall\,\mathbf{x}_0.$$

---

## 3. Required Code & API Deliverables

Implement the live detector interface, FFD and reconstruction in `/workspace/cbct4d/`. The FFD, reconstruction renderer and volume queries run on CUDA using the supplied package and extension. The live detector interface may run on CPU. Do not depend on external data, networks, hidden cases, case names, evaluation code or state shared across scans. Keep the supplied native CUDA backend, normalized units and camera conventions unchanged. Update the Python integration for §2.2.

### 3.0 Live detector interface (`cbct4d/panel.py`)

An independent `PanelStream(mix)` receives one exposure per call in acquisition order.

```python
mono, shift = stream.step(projections, invalid, gauge, monitor, soft, scatter, retain)
```

The arguments are the corresponding arrays in §4 indexed at the current exposure (NumPy scalars for scalar entries). The constructor receives only the scan's two mixture weights. Each call returns finite NumPy float32 arrays, a nonnegative `mono[H,W]` estimating the clean line integrals at the **actual** panel samples including invalid pixels, and `shift[2]` estimating additional panel displacement in signed u,v mm, each component within ±16. A fresh instance starts each scan. Only past and present arguments may affect the result. The examiner copies each result before supplying the next frame and runs this replay before writing the scan file. No file reads for measurement data, future access, delayed outputs or retrospective revision in this interface. The final 4D fit may use the whole calibrated scan.

The first call is exposure 0. Current telemetry and readout describe that same exposure. Time gaps introduce no additional state update beyond the specified recurrences. Interleaved scan instances must remain independent. Gauge and gain estimation are inference problems. Ties among candidate estimates are up to the implementation, subject to deterministic replay.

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
  - Computes tensor-product 64-point cubic B-spline sum $\mathbf{u}(\mathbf{x}) = \sum_{l,m,n=0}^{3} B_l(u_x) B_m(u_y) B_n(u_z)\,\mathbf{c}_{i_x, i_y, i_z}$.
  - When `self.return_jacobian` is `True` (and `C == 3`), returns `(disp, K)` where `disp` has shape `[P, 3]` and `K` has shape `[P, 3, 3]` with $K_{p, i, j} = \delta_{ij} + \frac{\partial u_{p, i}}{\partial x_{p, j}}$ computed analytically via $B'_l(u_a) / h_a$ (zero spatial derivative along clamped boundary axes).
  - When `self.return_jacobian` is `False`, returns `disp` of shape `[P, C]`.
  - Must be fully differentiable with PyTorch autograd with respect to BOTH `ctrl_grid` and `points` on CUDA.

For each axis, exactly equal clamp endpoints use the interior derivative. Only a raw coordinate strictly outside that interval zeros the displacement derivative column. An exact interior knot takes $u=0$ in the cell starting there.

### 3.2 Model integration in `cbct4d/gaussian/`
`cbct4d.gaussian.GaussianModel` (together with `cbct4d.gaussian.render` and `cbct4d.gaussian.query`) MUST remain functional and compatible with `cbct4d.ffd.FFD`, supporting physical timestamps $t \in [0, 1]$ and `unified=True, bspline=True` rendering and voxelization with motion. The starter `render_query.py` passes reference peaks to the dynamic backends. Implement §2.2 for `render` at the fine stage with both covariance options and `query` at a physical timestamp. Gradients of the transported opacity must reach both the spatial and temporal grids.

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
   - Must also write `panel.npz` with `mono` float32 [N_t,H,W] and `shift` float32 [N_t,2]. Both must reproduce the live outputs in order, maximum absolute difference ≤ 1e-5 in each array. Use those calibrated rays and geometry in the dynamic reconstruction.
   - Use the supplied `GaussianRasterizer.forward` with CUDA `deformJacobians` [N_g,3,3] in the dynamic fit on every scan. The verifier instruments this call. At least one dynamic rendered image per scan must receive a finite nonzero gradient in the fit with $\max |K-I|>10^{-6}$ over its CUDA Jacobians. Dummy calls do not qualify.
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
- `projections`: `float32 [N_t, H, W]` — dimensionless panel log readouts, possibly negative
- `angles`: `float32 [N_t]` — gantry rotation angles in radians
- `timestamps`: `float32 [N_t]` — strictly increasing physical acquisition timestamps in $[0, 1]$
- `DSD`, `DSO`: scalar `float32` — source-to-detector and source-to-isocenter distances (mm)
- `nVoxel`: `int32 [3]` — reconstruction volume grid dimensions `[Nx, Ny, Nz]`
- `dVoxel`: `float32 [3]` — isotropic voxel spacing (mm)
- `nDetector`: `int32 [2]` — detector size `[W_u, H_v]`
- `dDetector`: `float32 [2]` — detector pixel pitch `[du, dv]` (mm)
- `offOrigin`: `float32 [3]` — volume center offset (mm)
- `offDetector`: `float32 [2, N_t]` — nominal per-view detector offsets `[off_u, off_v]` (mm)
- `mode`: scalar string `"cone"`

Additional telemetry uses float32 except for the mask. All arrays are ordered by acquisition, with the two-element `mix` constant throughout a scan.

| Key | Shape | Meaning |
|---|---|---|
| `invalid` | [N_t,H,W] bool | True for a corrupt readout |
| `gauge` | [N_t,8] | Optical displacement readings, mm |
| `monitor` | [N_t,7] | Dimensionless incident flux monitors |
| `soft`, `scatter` | [N_t] each | Soft spectral fraction $f$ and scatter coefficient $s$ |
| `mix` | [2] | Lag weights $b_j \ge 0$, $\sum b_j<1$ |
| `retain` | [N_t,2] | Inter-exposure retention $r_{kj}\in[0,1]$, including resets |

View index $k$ refers to all input arrays at the same exposure, including column $k$ of `offDetector`. The physical clock has endpoints 0 and 1 at the first and last exposures. No interpolation by frame index or cyclic time wrapping applies to evaluation. Angles increase without wrapping. Training and evaluation use the same normalized time axis. In the supplied model a floating timestamp is physical time and an integer index selects a training timestamp.

### 4.0 Single-view tracking telemetry

Scored scans include an auxiliary feature localizer for a tagged motion phantom. At each training exposure exactly one localization camera is active. For zero-based view indices $k$ divisible by three (including 0), use the orthogonal arm at angle $\theta_k+\pi/2$ with rigid centered panel $(o_u,o_v)=(0,0)$. Otherwise use the primary camera at $\theta_k$ with its actual displaced panel. Both arms use the same DSO, DSD, pixel pitch, detector dimensions, pose convention and clock. There is no time offset. Missing observations never change this schedule. The primary attenuation measurement and all §4.1 state updates still occur at every exposure, including those with orthogonal localization. Only the primary camera supplies attenuation data. These virtual tags do not change the attenuation map. The instrument reports neither 3D coordinates nor a breathing signal. The tags and clinical evaluation landmarks are distinct. The public smoke scan has no tags.

- `tag_uv` is float32 $[N_t,M,2]$, in **mm** on the active localization detector. The final axis is ordered horizontal, vertical, positive in the directions of increasing column and row respectively. The origin is the geometric center of that panel. The same column index $m$ identifies the same material point throughout one scan. The number of features $M$ is at most 256. No cross-scan correspondence is defined.
- `tag_valid` is bool $[N_t,M]$. A false entry means no measurement and both stored coordinates are zero. A true entry can be an outlier. No values are imputed by the instrument. Do not assume that a feature is visible at either endpoint.
- Let $p_m$ be an unknown canonical world point. At exposure $k$, transform $D(p_m,t_k)$ to camera coordinates $(X,Y,Z)$ using the inverse pose in §2.1 with world lengths throughout. The ideal reading in mm is
  $$q_{km}=\mathrm{DSD}_{\rm mm}(X/Z,Y/Z)+(-o_u,+o_v),$$
  with that arm’s offsets in mm as defined above. Its continuous pixel indices are $(q_u/du+W/2-1/2,q_v/dv+H/2-1/2)$. Visibility requires $|q_u|<Wdu/2$ and $|q_v|<Hdv/2$ before noise. Visible features independently drop out with probability 0.12. Each recorded coordinate has independent zero-mean Gaussian error of standard deviation 0.48 mm. With probability 0.025 per recorded pair, both coordinates also receive independent Gaussian errors of standard deviation 8 mm. Readings are never rounded to pixels or clipped at the edge.
- Feature coordinates belong to the same moving material and zero-mean gauge as the volume. There is no required tag output. Hidden reference images, motion errors and safety checks use the same definitions whether or not the implementation uses these observations. Only the §3.0 arguments are available during the live replay.

### 4.1 Acquisition law

For actual panel displacement $d_k$ the optical channels measure $d_k\cdot(\cos(j\pi/8),\sin(j\pi/8))$ for $j=0,\ldots,7$. Each flux channel measures the same positive gain $g_k$. In the stress scans, gauge and monitor noise are independent Gaussian with standard deviations 0.22 mm and 0.003 respectively. One arbitrary channel per instrument per exposure may have an additional outlier. Gain near unity may jump within a scan. No monitor measures anatomy.

Let $P$ be the nonnegative monochromatic integral through the moving object on the actual ray at each pixel. For a given exposure the two spectral components and the scattered fluence define
$$T=f e^{-1.31P}+(1-f)e^{-0.79P},\qquad F=g[T+sG(1-T)].$$
$G$ is separable convolution on that exposure with normalized weights proportional to $e^{-i^2/8}$ for integer $i=-4,\ldots,4$ on both detector axes. Edges reflect without repeating the endpoint ($-1\mapsto1$, $W\mapsto W-2$, likewise for height). These are benchmark effective attenuation and scatter laws. The input coefficients may change on every view.

The normalized deposited signal is $X_k\sim\operatorname{Poisson}(I_0 F_k)/I_0$ independently per pixel. Each physical site has a slow dose state $A$ and two electronic lag states $H_j$, all initially zero. For row $v$ and column $u$, write $\overline A(u)=H^{-1}\sum_v A(v,u)$ for the column mean, where $H$ is detector height. The collection efficiency, saturating charge response, shared charge and accumulated dose obey
$$
L_k=0.65 A_{k-1}+0.35\overline A_{k-1},\qquad
\eta_k=[1+(0.14+0.18 f_k)L_k]^{-1},\qquad
Q_k=\frac{\eta_k X_k}{1+0.095 X_k},
$$
$$
S_k=0.84 Q_k+0.16 G(Q_k),\qquad A_k=0.92 A_{k-1}+0.08 X_k .
$$
The column mean broadcasts to all rows. $G$ is the same spatial operator as above. Electronic lag acts on shared charge. The delivered readout is
$$H_{kj}=r_{kj}H_{k-1,j}+(1-r_{kj})S_k,\qquad Y_k=(1-\sum_j b_j)S_k+\sum_j b_jH_{kj}+\epsilon_k,$$
$$\texttt{projections}_k=-\log\max(Y_k,1/I_0).$$
Here $\epsilon_k$ is independent normal read noise with standard deviation $\sigma_e/I_0$. The per-scan nuisance levels $I_0$ (7,000–28,000 photons) and $\sigma_e$ (8–16 counts) are unobserved. States follow hardware indices through gain jumps, spectrum changes and panel flex. A retention of one holds that electronic state, even at the initial exposure. Zero retention replaces it with the current shared charge. Neither affects $A$. Flagged sites are corrupted only after readout. All three states and the column mean still include the physical signal at those sites.

The public fixture has zero lag mixture, no collection loss or sharing, no noise and constant telemetry. It exercises shapes and integration only. Scored acquisitions have positive total lag mixture and use the full law.

### 4.2 Scan coverage

Hidden evaluation scans span **12 non-stationary clinical dynamic CBCT regimes** on 3D thoracic/upper-abdominal anatomy (ribs, spine, lungs, vascular trees, heart, curved diaphragm dome, liver, trachea, and 1–2 moving pulmonary nodules/tumors) with:
- Irregular breathing amplitude modulation, baseline drift, out-of-phase respiratory hysteresis, non-periodic deep-inhale/exhale transients, and multi-mode respiratory + higher-frequency cardiac/bilateral motion (up to 3 independent spatio-temporal modes, excursions up to ~22 mm);
- Strong anisotropic lung compression and local shear;
- Centered full-fan and displaced half-fan detector geometries (`offDetector` up to ~40% of detector width);
- Full $360^\circ$ and short-scan limited-arc ($\sim 230^\circ$–$250^\circ$) trajectories with sparse views ($N_t \in [40, 64]$) and non-uniform acquisition timestamps;
- Realistic low-dose cone-beam quantum Poisson + electronic Gaussian noise plus sparse defective flat-panel detector pixels and single-pixel readout stripes (approximately 0–2% persistent defects plus up to two intermittent single-pixel stripes).

---

## 5. Independent Verifier Evaluation & Passing Thresholds

For each scan that passes its live gate, the verifier executes `python3 -m cbct4d.reconstruct`, loads `model.npz`, calls `evaluate_deformation`, and **independently renders** all dynamic 4D volumes (via `GaussianVoxelizer` with $\boldsymbol{\Sigma}_t = \mathbf{K}\boldsymbol{\Sigma}_0\mathbf{K}^T$) and held-out unseen-angle/unseen-timestamp cone-beam projections (via `GaussianRasterizer` with `deformJacobians=K`).

### 5.1 Hard Physical, Structural, & Code-Path Invariants (ALL 12 regimes MUST pass)
1. **FFD & Upstream Integration**: `cbct4d.ffd.FFD` passes exact cubic B-spline interpolation, exact analytical Jacobian ($< 10^{-3}$ relative Frobenius error vs central FD in smoke), and PyTorch CUDA autograd checks; `cbct4d.gaussian.GaussianModel` + `render` + `query` execute cleanly on GPU; `evaluate_deformation` evaluates through `cbct4d.ffd.FFD`.
2. **Valid Gaussian Budget**: $100 \le N_g \le 8000$, all arrays finite, `density >= 0`, `scaling > 0`, $\|\mathbf{q}_n\|_2 \in [0.999, 1.001]$.
3. **Exact Analytical Jacobian Consistency**: On random interior ROI query points at evaluated timestamps, relative Frobenius error between returned $\mathbf{K}(\mathbf{x}_0, t)$ and central finite differences of $\mathbf{D}(\mathbf{x}_0, t)$ must satisfy $\le 5.0 \times 10^{-3}$.
4. **Canonical Zero-Temporal-Mean Gauge**: Across interior ROI query points over training timestamps $\{t_k\}$, $\max_{\mathbf{x}_0} \|\frac{1}{N_t}\sum_k \mathbf{u}(\mathbf{x}_0, t_k)\|_2 / \text{scene\_scale} \le 0.25\text{ mm}$.
5. **Diffeomorphic Non-Folding Safety**: At all moving-ROI voxels at the eight volume times, at up to 128 sampled moving voxels at every training time and at all Gaussian centers at the eight volume and six held-out times:
   - Zero folded voxels: fraction with $\det \mathbf{K} \le 0$ MUST be `0.0%`.
   - Minimum Jacobian determinant: $\min \det \mathbf{K} \ge 0.30$.
   - Maximum Jacobian determinant: $\max \det \mathbf{K} \le 2.50$.

### Numerical checks

- Float32 FFD tests cover isotropic and anisotropic grids, shifted origins, out-of-bounds queries and the displacement-only ten-channel case. Absolute component errors against float64 cubic interpolation must be < 1e-4 for displacement and < 5e-4 for $K$. Clamped columns must match the corresponding identity columns with absolute tolerance 1e-4 and relative tolerance 1e-5. For affine control values sampled at the knots the interior limits are < 1e-4 and < 2e-4 respectively.
- The FFD spatial finite-difference check in the public smoke uses a world step of 1e-3 and requires relative Frobenius error < 1e-3. Hidden autograd checks require finite gradients of a random linear functional of both outputs. For each of points and controls, the directional derivative along a unit direction must differ from a centered difference (step 1e-3) by < 5e-3 relative to max(abs(difference quotient),1e-4).
- On interleaved live scans, every committed image and shift must match isolated sequential replay to maximum absolute difference ≤ 1e-6.
- The integrated renderer's two covariance paths must agree to max absolute error < 1e-4. The joint projection and volume loss must give nonzero finite gradients for centers, density, scale, rotation and both spline grids.
- Integration uses 128 Gaussians with positive peaks and an interior, nonrigid spline deformation. Each fine render path and dynamic query must make one corresponding CUDA backend call with opacity shape [128,1]. For each path let $a=\rho/\det K$ at the deformed Gaussians' reference centers. Maximum componentwise $|\hat a-a|/\max(a,10^{-8})$ must be ≤ 1e-4. For linearly spaced weights from 0.25 to 1.25 inclusive in Gaussian order, concatenate gradients of the weighted sum of opacities with respect to the spatial and temporal grids. Their Euclidean error relative to the gradient of the same sum of $a$, with reference norm floored at 1e-8, must be ≤ 1e-3.
- The continuous hook must return finite arrays of the specified shapes and types, including a single point, unordered times, endpoints and points outside the cube. Its ROI calls must invoke `FFD.forward` on tensors with a rank-four control lattice. No dummy calls. On the same FD probes, replacing all lattices passed to `FFD.forward` by zeros must restore zero displacement and identity Jacobians within maximum component error 1e-5. The hook FD check uses up to 32 moving voxels, times 1/7, 4/7, 6/7 and step 1e-3 world on each axis. Relative error is the Frobenius norm of the stacked difference divided by the larger of the FD norm and 1e-8. Gauge probes use up to 128 moving voxels.
- Batch consistency applies to unordered and repeated times. At volume time indices [6,1,4,1] (zero based), a mixed batch of the first 32 Gaussian centers, up to 32 moving voxels and the landmarks must agree with separate evaluations to maximum absolute component error ≤ 1e-5 for all displacements and for the Gaussian Jacobians.

### 5.2 Quantitative BME Metrics (Dual-Lock: Pooled Mean AND Per-Regime Worst Case)

Let $\Omega_{\text{FOV}}$ be the cylindrical in-plane FOV mask ($x^2 + y^2 \le 0.82^2$ in world coords), $\Omega_{\text{mov}} \subset \Omega_{\text{FOV}}$ be the moving anatomical ROI (voxels with reference attenuation $> 0.002\,\text{mm}^{-1}$ and max ground-truth displacement $> 0.035$ world units), and $\mathcal{T}_{\text{eval}}$ be 8 timestamps $t=i/7$ for $i=0,\ldots,7$ including both endpoints (use these same eight times for the maximum displacement defining the moving ROI):
- **`vol_rmse_e3`** ($10^{-3}\,\text{mm}^{-1}$, ↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ of $10^3 \sqrt{\operatorname{mean}_{\Omega_{\text{FOV}}}(\hat{\phi}_t - \phi^{\text{gt}}_t)^2}$.
- **`moving_dssim`** (↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ of $1 - \operatorname{SSIM}_{\text{3D}}(\hat{\phi}_t, \phi^{\text{gt}}_t; \Omega_{\text{mov}})$ (axial-slice $5\times 5$ local SSIM averaged over $\Omega_{\text{mov}}$ with $L = \max_{\Omega_{\text{mov}}} \phi^{\text{gt}}_t$).
- **`heldout_proj_nrmse_pct`** (%, ↓): Mean over 6 held-out unseen views/timestamps of $100 \times \sqrt{\operatorname{mean}(\hat{P} - P^{\text{clean}})^2} / \max(P^{\text{clean}})$.
- **`dvf_epe_mm`** (mm, ↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ and $\mathbf{x}_0 \in \Omega_{\text{mov}}$ of $\|\hat{\mathbf{u}}(\mathbf{x}_0, t) - \mathbf{u}^{\text{gt}}(\mathbf{x}_0, t)\|_2 / \text{scene\_scale}$.
- **`tumor_tre_mm`** (mm, ↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ and tumor landmark centers of $\|\hat{\mathbf{u}}(\mathbf{c}_m, t) - \mathbf{u}^{\text{gt}}(\mathbf{c}_m, t)\|_2 / \text{scene\_scale}$.
- **`jac_det_mae`** (↓): Mean over $t \in \mathcal{T}_{\text{eval}}$ and $\mathbf{x}_0 \in \Omega_{\text{mov}}$ of $|\det \hat{\mathbf{K}}(\mathbf{x}_0, t) - \det \mathbf{K}^{\text{gt}}(\mathbf{x}_0, t)|$.


The moving SSIM window is a unit-sum Gaussian with standard deviation 1.5 pixels, zero padding of two pixels and no masking before local statistics. Use weighted population moments, $C_1=(0.01L)^2$, $C_2=(0.03L)^2$ and
$$SSIM=\frac{(2m_xm_y+C_1)(2c_{xy}+C_2)}{(m_x^2+m_y^2+C_1)(v_x+v_y+C_2)}.$$
Here $m,v,c$ denote local means, variances and covariance. Average the map only over the moving ROI. Clean reference volumes use $\phi_0(\mathbf x_0)/\det K(\mathbf x_0,t)$ at inverse-warped voxel centers $\mathbf x_0$. The clean reference ray integrals use trilinear volume sampling on the voxel-center grid with zero exterior values for every out-of-bounds neighbor (`align_corners=False`). Each uses 160 equally spaced samples including both endpoints at source distances DSO ± (half the volume diagonal + 0.05) in normalized world units, summed with weight equal to the sample spacing in mm. Held-out views use nominal offsets and no detector degradation. The six times are 0.09, 0.24, 0.41, 0.58, 0.75 and 0.91. Let $A$ be the scan arc in radians, $2\pi$ for full scans (last angle excluded) or the last minus first angle for short scans (endpoints included). $\theta(t)$ is interpolated piecewise linearly in physical time through the original training angles, taking the exact sample values at knots. The held-out angle is $\theta_0+((\theta(t)-\theta_0+0.37A)\bmod A)$. The held-out normalization denominator has a floor of 1e-8. For voxelizer support radii the principal scales are square roots of the transported covariance eigenvalues floored at 1e-10. The full transported covariance is passed unchanged.

- **`tracking_mm`** = 0.85 × `dvf_epe_mm` + 0.15 × `tumor_tre_mm`. The two components are reported separately for diagnosis.
- **`preview_peak5`** measures live line-integral accuracy in nominal camera coordinates. For each view and integer pixel $(v,u)$ excluding four outer rows and columns on each side, sample `mono` bilinearly at $(v+d_v/\mathrm{dv}, u-d_u/\mathrm{du})$ with nearest-edge extension and that view's estimated shift. The reference is the same sampling of clean actual-panel $P$ with true shift. Let $e_k$ be the mean absolute difference over all included pixels of view $k$, including flagged defects. The scan score is $\max_{0\le i\le N_t-5}\frac15\sum_{k=i}^{i+4}e_k$ over all contiguous five-view windows, without wrapping. A scan exceeding the live ceiling fails immediately and is withheld from the offline worker. The other live scans are still assessed. Here $\mathrm{du},\mathrm{dv}$ are the detector pitches in mm.

### Dual limits

All six errors must satisfy both columns. Pooling uses the unweighted arithmetic mean of the 12 per-scan scores. Compare before rounding. A missing or nonfinite score fails.

| Error | Maximum mean | Maximum on each scan |
|---|---:|---:|
| `vol_rmse_e3` | 0.6 | 0.622 |
| `moving_dssim` | 0.0425 | 0.046 |
| `heldout_proj_nrmse_pct` | 0.6 | 0.65 |
| `tracking_mm` | 0.233 | 0.271 |
| `preview_peak5` | 0.00957 | 0.0106 |
| `jac_det_mae` | 0.00645 | 0.00855 |

Use the individual limits below for the specified protocols. The pooled limits always apply to all twelve scans together. The half-fan condition uses nominal offsets and the short-arc condition uses unwrapped angles. Apply the half-fan limits first, then short-arc limits, then high-lag limits. Each override changes only the listed metric. All unlisted limits stay as above.

| Protocol | Metric | Maximum on each scan |
|---|---|---:|
| Half-fan | `vol_rmse_e3` | 0.669 |
| Half-fan | `moving_dssim` | 0.0485 |
| Half-fan | `heldout_proj_nrmse_pct` | 0.76 |
| Half-fan | `tracking_mm` | 0.355 |
| Half-fan | `preview_peak5` | 0.0088 |
| Half-fan | `jac_det_mae` | 0.0094 |
| Short arc | `tracking_mm` | 0.265 × 47 / (N_t − 1) |
| Short arc | `jac_det_mae` | 0.00745 |
| Short arc | `preview_peak5` | 0.0109 |
| High lag | `preview_peak5` | 0.01535 |

Half-fan means `max(abs(offDetector[0])) > 0.20 * nDetector[0] * dDetector[0]`. Short arc means `angles[-1] - angles[0] <= 1.5 * pi` radians. High lag means the sum of the two stored `mix` weights in float64 is at least 0.25. Higher lag reduces the contribution of the current exposure and amplifies noise in live estimates. The geometry limits account for truncation, angular coverage and the fraction of a scan covered by the five-exposure window.

The short-arc tracking limit scales with the mean time between exposures relative to a 48-view scan. Use the actual number of training timestamps, including both endpoints. Do not round the result.

For each metric, pooled margin is 100 times one minus the ratio of the unweighted mean error to the pooled ceiling. Worst-case margin is 100 times one minus the maximum of each scan error divided by its applicable ceiling.

### 5.3 Execution, resources and repeatability

The verifier runs the module as `__main__` with CLI arguments in a separate reusable Python worker. It uses seed 0 and new output directories. Close files and return normally after each scan. Do not terminate the interpreter. Each CLI call has 180 seconds and the complete verifier has 1,200 seconds. The environment provides two CPUs, one GPU and 4096 MiB container memory.

The measured resource limit is peak CLI worker RSS plus the larger of the worker and evaluator peak PyTorch CUDA allocated bytes, at most 3 GiB. Each CUDA peak must be at most 2 GiB. RSS is Linux process high-water memory. CUDA peaks use `torch.cuda.max_memory_allocated`. The evaluator includes the public hooks and independent rendering. This accounting estimate differs from simultaneous system residency.

A repeat of the same scan and seed must reproduce the panel log within the absolute tolerance in §3.3. Over the six world points (0,0,0), (−0.25,0.10,−0.15), (0.22,−0.05,0.18), (−0.18,−0.12,0.05), (0.15,0.18,−0.22) and (0,0.25,0.10) at times 0, 0.37, 0.82 and 1, mean Euclidean displacement change must be ≤ 0.008 world units and mean absolute determinant change ≤ 0.012. The full-volume RMSE between reconstructions at 0.37 multiplied by 1000 must be ≤ 0.65. This physical repeatability check accommodates reordered splats and floating-point CUDA reductions.

Reward is 1.0 exactly when all integration checks, scan requirements, dual limits, repeatability and resource checks pass. Any failure gives 0.0.
