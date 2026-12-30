from pathlib import Path
import sys,re
p=Path(sys.argv[1])
s=p.read_text()
s=s.replace('solely from raw unsorted 2D cone-beam X-ray projections','solely from chronological, phase-unbinned 2D cone-beam detector measurements and instrument telemetry').replace('projections and instrument telemetry','measurements and instrument telemetry')
s=s.replace('storing dimensionless X-ray line integrals', 'storing dimensionless raw log readouts as specified in §4. The target monochromatic integrals are')
s=s.replace('Scaling `projections`','Scaling calibrated monochromatic integrals').replace('This loading and scaling is implemented in','The reader scales whatever is stored, with no calibration or offset correction, in')
s=s.replace('Displaced half-fan detector offsets `offDetector` (`[2, N_t]` in mm, `[off_u, off_v]`) are applied per view.', 'The actual training offset is `offDetector[:, k] + shift[k]` in mm. The camera internally negates the vertical component for its projection matrix.')
s=s.replace('All deliverables live inside `/workspace/cbct4d/` and MUST execute on the CUDA GPU using the installed `xray_gaussian_rasterization_voxelization` backend and `cbct4d` package.', '''Implement the live detector interface, FFD and reconstruction in `/workspace/cbct4d/`. The FFD, reconstruction renderer and volume queries run on CUDA using the supplied package and extension. The live detector interface may run on CPU. Do not depend on external data, networks, hidden cases, case names, evaluation code or state shared across scans. Do not change the backend or its physical conventions.

### 3.0 Live detector interface (`cbct4d/panel.py`)

An independent `PanelStream(mix)` receives one exposure per call in acquisition order.

```python
mono, shift = stream.step(projections, invalid, gauge, monitor, soft, scatter, retain)
```

The arguments are the corresponding arrays in §4 indexed at the current exposure (NumPy scalars for scalar entries). The constructor receives only the scan's two mixture weights. Each call returns finite NumPy float32 arrays, a nonnegative `mono[H,W]` estimating the clean line integrals at the **actual** panel samples including invalid pixels, and `shift[2]` estimating additional panel displacement in signed u,v mm, each component within ±16. A fresh instance starts each scan. Only past and present arguments may affect the result. The examiner copies each result before supplying the next frame and runs this replay before writing the scan file. No file reads for measurement data, future access, delayed outputs or retrospective revision in this interface. The final 4D fit may use the whole calibrated scan.''')
s=s.replace('   - May write any', '''   - Must also write `panel.npz` with `mono` float32 [N_t,H,W] and `shift` float32 [N_t,2]. Both must reproduce the live outputs in order, maximum absolute difference ≤ 1e-5 in each array. Use those calibrated rays and geometry in the dynamic reconstruction.
   - Use the supplied `GaussianRasterizer.forward` with CUDA `deformJacobians` [N_g,3,3] in the dynamic fit on every scan. The verifier instruments this call.
   - May write any''')
s=s.replace('— measured cone-beam X-ray line integrals (dimensionless, $\\int \\mu\\,ds_{\\text{mm}}$)','— dimensionless panel log readouts, possibly negative')
s=s.replace('— per-view detector offsets','— nominal per-view detector offsets')
s=s.replace('Hidden evaluation scans span',r'''Additional telemetry uses float32 except for the mask. All arrays are ordered by acquisition, with the two-element `mix` constant throughout a scan.

| Key | Shape | Meaning |
|---|---|---|
| `invalid` | [N_t,H,W] bool | True for a corrupt readout |
| `gauge` | [N_t,8] | Optical displacement readings, mm |
| `monitor` | [N_t,7] | Dimensionless incident flux monitors |
| `soft`, `scatter` | [N_t] each | Soft spectral fraction $f$ and scatter coefficient $s$ |
| `mix` | [2] | Lag weights $b_j \\ge 0$, $\\sum b_j<1$ |
| `retain` | [N_t,2] | Inter-exposure retention $r_{kj}\\in[0,1)$, including resets |

### 4.1 Acquisition law

For actual panel displacement $d_k$ the optical channels measure $d_k\\cdot(\\cos(j\\pi/8),\\sin(j\\pi/8))$ for $j=0,\\ldots,7$. Each flux channel measures the same positive gain $g_k$. In the stress scans, gauge and monitor noise are independent Gaussian with standard deviations 0.22 mm and 0.003 respectively. One arbitrary channel per instrument per exposure may have an additional outlier. Gain near unity may jump within a scan. No monitor measures anatomy.

Let $P$ be the nonnegative monochromatic integral through the moving object on the actual ray at each pixel. For a given exposure the two spectral components and the scattered fluence define
$$T=f e^{-1.31P}+(1-f)e^{-0.79P},\\qquad F=g[T+sG(1-T)].$$
$G$ is separable convolution on that exposure with normalized weights proportional to $e^{-i^2/8}$ for integer $i=-4,\\ldots,4$ on both detector axes. Edges reflect without repeating the endpoint ($-1\\mapsto1$, $W\\mapsto W-2$, likewise for height). These are benchmark effective attenuation and scatter laws. The input coefficients may change on every view.

Before detector lag, the normalized pixel signal $X_k$ has law $\\operatorname{Poisson}(I_0F_k)/I_0$. Each physical detector pixel stores two independent residual signals with zero initial conditions. The delivered readout is
$$H_{kj}=r_{kj}H_{k-1,j}+(1-r_{kj})X_k,\\qquad Y_k=(1-\\sum_j b_j)X_k+\\sum_j b_jH_{kj}+\\epsilon_k,$$
$$\\texttt{projections}_k=-\\log\\max(Y_k,1/I_0).$$
Here $\\epsilon_k$ is independent normal read noise with standard deviation $\\sigma_e/I_0$. The per-scan nuisance levels $I_0$ (7,000–28,000 photons) and $\\sigma_e$ (8–16 counts) are unobserved. Pixel memory follows hardware indices through spectral switches, gain jumps and flex. A zero retention replaces that component with the current signal. Corruption of flagged pixels occurs **after** this process and does not reset either history. The smoke fixture is a clean, constant-instrument special case.

### 4.2 Scan coverage

Hidden evaluation scans span'''.replace('\\\\','\\'))
s=s.replace('up to ~3% corrupted pixels','up to 2% persistent defects plus up to two intermittent single-pixel stripes')
s=s.replace('For each hidden scan, the verifier executes', 'After live replay for each scan, the verifier executes')
s=s.replace('Across interior moving-ROI voxels at all evaluated timestamps:', 'At all moving-ROI voxels at the eight volume times, at up to 128 sampled moving voxels at every training time and at all Gaussian centers at the eight volume and six held-out times:')
s=s.replace('### 5.2 Quantitative',r'''### Numerical checks

- Float32 FFD tests cover isotropic and anisotropic grids, shifted origins, out-of-bounds queries and the displacement-only ten-channel case. Absolute component errors against float64 cubic interpolation must be < 1e-4 for displacement and < 5e-4 for $K$. Clamped columns must equal the corresponding identity columns within 1e-4. For affine control values sampled at the knots the interior limits are < 1e-4 and < 2e-4 respectively.
- The FFD spatial finite-difference check in the public smoke uses a world step of 1e-3. Hidden autograd checks require finite gradients of a random linear functional of both outputs. For each of points and controls, the directional derivative along a unit direction must differ from a centered difference (step 1e-3) by < 5e-3 relative to max(abs(difference quotient),1e-4).
- The integrated renderer's two covariance paths must agree to max absolute error < 1e-4. The joint projection and volume loss must give nonzero finite gradients for centers, density, scale, rotation and both spline grids.
- The continuous hook must return finite arrays of the specified shapes and types, including a single point, unordered times, endpoints and points outside the cube. Its ROI calls must invoke `FFD.forward` on tensors with a rank-four control lattice. No dummy calls. The hook FD check uses up to 32 moving voxels, times 1/7, 4/7, 6/7 and step 1e-3 world on each axis. Relative error is the Frobenius norm of the stacked difference divided by the larger of the FD norm and 1e-8. Gauge probes use up to 128 moving voxels.

### 5.2 Quantitative''')
s=s[:s.index('**Required Passing Thresholds')]
s+=r'''
The moving SSIM window is a unit-sum Gaussian with standard deviation 1.5 pixels, zero padding of two pixels and no masking before local statistics. Use weighted population moments, $C_1=(0.01L)^2$, $C_2=(0.03L)^2$ and
$$SSIM=\\frac{(2m_xm_y+C_1)(2c_{xy}+C_2)}{(m_x^2+m_y^2+C_1)(v_x+v_y+C_2)}.$$
Here $m,v,c$ denote local means, variances and covariance. Average the map only over the moving ROI. Clean reference volumes evaluate reference attenuation at the inverse-warped voxel centers. The clean reference ray integrals use trilinear volume sampling with zero exterior. Held-out views use nominal camera offsets and no detector degradation.

- **`tracking_mm`** = 0.85 × `dvf_epe_mm` + 0.15 × `tumor_tre_mm`. The two components are reported separately for diagnosis.
- **`preview_mae`** measures live line-integral accuracy in nominal camera coordinates. For each view and integer pixel $(v,u)$ excluding four outer rows and columns on each side, sample `mono` bilinearly at $(v+d_v/\\mathrm{dv}, u-d_u/\\mathrm{du})$ with nearest-edge extension and that view's estimated shift. The reference is the same sampling of clean actual-panel $P$ with true shift. Average absolute difference over all included pixels and views, including flagged defects. Here $\\mathrm{du},\\mathrm{dv}$ are the detector pitches in mm.

### Dual limits

All six errors must satisfy both columns. Pooling uses the unweighted arithmetic mean of the 12 per-scan scores. Compare before rounding. A missing or nonfinite score fails.

| Error | Maximum mean | Maximum on each scan |
|---|---:|---:|
| `vol_rmse_e3` | 1.87 | 2.16 |
| `moving_dssim` | 0.203 | 0.247 |
| `heldout_proj_nrmse_pct` | 1.90 | 2.29 |
| `tracking_mm` | 2.47 | 3.50 |
| `preview_mae` | 0.01355 | 0.0262 |
| `jac_det_mae` | 0.0545 | 0.076 |

### 5.3 Execution, resources and repeatability

The verifier runs the module as `__main__` with CLI arguments in a separate reusable Python worker. It uses seed 0 and new output directories. Close files and return normally after each scan. Do not terminate the interpreter. Each CLI call has 180 seconds and the complete verifier has 1,200 seconds. The environment provides two CPUs, one GPU and 4096 MiB container memory.

The measured resource limit is peak CLI worker RSS plus the larger of the worker and evaluator peak PyTorch CUDA allocated bytes, at most 3 GiB. Each CUDA peak must be at most 2 GiB. RSS is Linux process high-water memory. CUDA peaks use `torch.cuda.max_memory_allocated`. The evaluator includes the public hooks and independent rendering. These are accounting limits, not a measurement of simultaneous whole-system residency.

A repeat of the same scan and seed must reproduce the panel log within the absolute tolerance in §3.3. Over six interior probes at times 0, 0.37, 0.82 and 1, mean Euclidean displacement change must be ≤ 0.008 world units and mean absolute determinant change ≤ 0.012. The full-volume RMSE between reconstructions at 0.37 multiplied by 1000 must be ≤ 0.65. This physical repeatability check accommodates reordered splats and floating-point CUDA reductions.

Reward is 1.0 exactly when all integration checks, scan requirements, dual limits, repeatability and resource checks pass. Any failure gives 0.0.
'''.replace('\\\\','\\')
p.write_text(s)
