# Provenance & Paper-to-Repo Grounding (PRIVATE — Role A Only)

> **CONFIDENTIAL AUTHORING RECORD**: Never copy or leak into `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/`.

## Paper Citation & Metadata
- **Title**: *DIGS: Dynamic CBCT Reconstruction using Deformation-Informed 4D Gaussian Splatting and a Low-Rank Free-Form Deformation Model*
- **Authors**: Yuliang Huang, Imraj Singh, Thomas Joyce, Kris Thielemans, Jamie R. McClelland (UCL Hawkes Institute & Department of Medical Physics and Biomedical Engineering, University College London; Elekta AB)
- **Venue / Year**: MICCAI 2025 (`arXiv:2506.22280v1 [eess.IV]`, 27 Jun 2025)
- **Paper URL**: `https://arxiv.org/pdf/2506.22280.pdf`
- **Official Repository**: `https://github.com/yuliang-huang/digs`
- **Pinned Commit SHA**: `575539cdb5b36592a2f1a26dceabebb723b02996`
- **Subdomain / Stack**: `T02_BIIP_TECH` (`Theme 2: Biomedical Imaging Technology`), `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`, NVIDIA GB10 CUDA 13.0)

## Paper Sections / Equations / Algorithms ↔ Official Upstream Repository Mapping

| Paper Section / Equation | Mathematical / Physical Mechanism | Official Upstream Repository File(s) | Cleaned Task Workspace Mapping (`tasks/.../environment/`) |
|---|---|---|---|
| **Sec. 3.1, Eq. (1)–(4)** | 3D Gaussian attenuation field $\phi_x = \sum_n G_n(x \mid \rho_n, \mu_n, \Sigma_n)$, $\Sigma_n = R_n S_n S_n^T R_n^T$; cone-beam EWA 2D splatting approximation with integration bias factor $\tilde{\rho}_n = \rho_n \sqrt{2\pi \det(\hat{\Sigma})/\det(\hat{\Sigma}_{2\times 2})}$ | `digs/submodules/xray-gaussian-rasterization-voxelization/cuda_rasterizer/{forward.cu, backward.cu, rasterizer_impl.cu}`, `cuda_voxelizer/{forward.cu, backward.cu, voxelizer_impl.cu}`, `digs/dataset/{cameras.py, dataset_readers.py}`, `digs/utils/{graphics_utils.py, gaussian_utils.py}` | `cuda_ext/xray_gaussian_rasterization_voxelization/` (compiled & installed natively for `sm_121` CUDA 13.0 in Docker image), `cbct4d/dataset/{cameras.py, dataset_readers.py}`, `cbct4d/utils/{graphics_utils.py, gaussian_utils.py}` |
| **Sec. 3.2, Eq. (5)–(8)** | Deformation-Informed (DI) 4DGS: unified DVF warping of Gaussian means $\mu_{n,t} = D(\mu_{n,0}, t)$ and analytical Jacobian covariance transport $\Sigma_{n,t} = K \Sigma_{n,0} K^T$ with $K = \nabla_\mu D(\mu_{n,0}, t)$ and constant $\rho_n$; Ablation 1 (decoupled / no-DI) | `digs/gaussian/gaussian_model.py` (`GaussianModel.deformation`, `build_covariance_from_scaling_rotation`), `digs/gaussian/render_query.py` (`render`, `query`, `query_with_motion`), `cuda_rasterizer/{forward.cu, backward.cu}` (`computeCov3D(..., deformJacobian, ...)`) | `cbct4d/gaussian/gaussian_model.py`, `cbct4d/gaussian/render_query.py`, CUDA `deformJacobians` forward/backward kernels in `xray_gaussian_rasterization_voxelization` |
| **Sec. 3.3, Eq. (9)–(11)** | Explicit low-rank 3D cubic B-spline Free-Form Deformation (FFD) $D(x, t) = x + \sum_{r=1}^{N_r} \omega_r(t) u_r(x)$, exact analytical Jacobian $K(x, t) = I + \sum_{r=1}^{N_r} \omega_r(t) \nabla u_r(x)$, 1D cubic B-spline temporal basis $\omega_r(t)$; Ablation 2 (no FFD) | `digs/gaussian/gaussian_model.py` (`temporal_bspline`, `setup_v_grid`, `setup_t_grid`, `from ffd import FFD`); missing external submodule `digs/submodules/fast-free-form-deformation` | `cbct4d/ffd.py` (starter skeleton implemented by solver), `cbct4d/gaussian/gaussian_model.py` |
| **Sec. 4.1–4.3 & Sec. 5** | Dynamic cone-beam CT geometry with displaced half-fan detector (`offDetector`), quantum Poisson + electronic Gaussian noise, variable-amplitude drifting respiratory motion, non-folding diffeomorphic DVF (`cidX`), dynamic image RMSE and PSNR in the FOV. Motion, tumor, SSIM, Jacobian and projection gates extend the paper | `train.py`, `test.py`, `digs/utils/{loss_utils.py, image_utils.py}`, `digs/arguments/__init__.py` | `cbct4d/utils/{loss_utils.py, image_utils.py}`, `cbct4d/arguments/__init__.py`, `cbct4d/reconstruct.py` (starter skeleton implemented by solver) |

## Upstream Compatibility Fixes Applied for ARM64 / CUDA 13.0 / PyTorch 2.14
1. Added `#include <cstdint>` in `cuda_rasterizer/rasterizer_impl.h` and `cuda_voxelizer/voxelizer_impl.h` for GCC/C++20 compliance.
2. Replaced deprecated `.data<T>()` with `.data_ptr<T>()` in `rasterize_points.cu` and `voxelize_points.cu`.
3. Fixed `cub::DeviceRadixSort::SortPairs` `end_bit` argument on 32-bit `uint32_t` tile keys (`32 + bit` → `bit`) in `rasterizer_impl.cu` and `voxelizer_impl.cu` (required by CUB in CUDA 13.0).
4. Installed standard system header `libglm-dev` (matching empty `third_party/glm` git submodule) and compiled with `TORCH_CUDA_ARCH_LIST="12.1"` for GB10 ARM64.
5. Removed external `tigre`, `itk-rtk`, `plyfile`, `simple_knn`, and `nibabel` dependencies from the core reconstruction pipeline; replaced `distCUDA2` with deterministic `scipy.spatial.cKDTree` / PyTorch nearest-neighbor distances; stripped all author/institution/URL provenance comments from files copied into `tasks/.../environment/`.

## Round 1 extensions

The original paper's Eqs. 1–11, geometry, training pathways and covariant deformation remain the target. I checked the local upstream checkout again at the SHA above. The spectral mixture, displaced-panel telemetry, scatter, two residual signals, resets, switched gain and live preview score are **benchmark extensions**. They are a defined synthetic acquisition model for this task. They make no claim about a particular clinical scanner or patient cohort. The historical Round 1 simulator acts on the ray integrals from the moving volume. The reconstruction still sees the upstream `Scene`, per-view `Camera`, temporal spline and native CUDA rasterization and voxelization. The public package now also exposes `cbct4d.panel.PanelStream`. The archive source replay lives only in the private controls.

## Round 2 extensions

The upstream checkout still resolves to the commit above. The implementation retains the paper's unbinned dynamic Gaussian representation, camera transforms, spatial and temporal splines and Jacobian covariance transport. Round 2 changes the peak attenuation law of §3.2. The synthetic material has fixed mass attenuation coefficient, so local compression multiplies the peak by the reciprocal Jacobian determinant. The opacity input and its gradient pass through the existing CUDA rasterization and voxelization interfaces. No CUDA kernels were replaced. Independent reference anatomy uses inverse material transport on a voxel grid followed by cone-beam ray integration.

The synthetic dose-dependent collection efficiency, shared column load, saturating charge, spatial sharing and two lag stores belong to the benchmark. The prescribed breathing and cardiac traces represent programmed phantom tests. These are engineering simulations without clinical performance claims. Round 2 acquisition and reference implementations are in tests/phantom_sim.py. The acceptance and integration tests are in tests/run_verifier.py and tests/worker_runner.py. The archive recovery, Docker receipts and calibrated limits are under a-controls. Earlier Role A evidence is preserved under a-controls-round1.


## Round 3 fairness repair

The paper reports PSNR and RMSE on six simulated cases. Its Section 4.2 uses joint Adam fitting and Section 3.3 uses a low-rank spline field. The new blind solver implements that optimization with a smaller measurement-derived cloud, zero spatial controls, and two time factors estimated from actual detector centroids and their rate of change. Regularization is independent of organ locations. No spatial function from the synthetic phantom enters the fit. Only the scanner, live telemetry, measurements and public package are available to the solution. Density transport, detector history and the six benchmark errors remain benchmark extensions.

The native repository revision and cleaned source mapping above were rechecked during repair. The release uses CUDA graphs for repeated fixed-shape evaluations within each subject. The parity check in `a-controls/r3/cross.log` compares every array emitted by the old and new simulators on the development scans. Independent rendering, clinical safety probes and eligibility remain in the hidden verifier.

## Round 4 instrumented phantom and blind motion inference

The full text, local links and the exact upstream SHA above were checked again. Sections 3.1–3.3 provide the attenuation representation, differentiable ray projection, coupled mean and covariance transport and low-rank spline kinematics. Section 4.1 motivates displaced detectors, irregular breathing, noise and drift. Section 4.2 jointly optimizes the canonical cloud and spatial and temporal grids. The benchmark scales the computation down for an offline worker. The paper uses 80,000 initial points and two modes. This revision uses a scan-derived 6,200-point cloud and three modes. The native code, covariance convention and camera paths in the mapping above remain in use.

A synthetic auxiliary localizer for an instrumented QA phantom is a new benchmark extension. It supplies noisy, incomplete single-view observations at training exposures. It is a model of a localization channel, not a claim that the original clinical data or paper supplied tagged projections. Virtual features add no material to the attenuation model. The simulator samples material points independently of tumor centers and the moving ROI, projects through the displaced primary camera or, every third exposure starting with index zero, a centered orthogonal arm and reports only noisy detector coordinates and validity. The acquisition stream remains strictly causal and sees no tag channels. Neither 3D reference geometry nor any motion target, landmark list, deformation field, holdout readout or simulator coefficients are provided to the solver.

The estimator intersects noisy rays, initializes multiple temporal factors from measured parallax, and estimates unknown 3D positions and spline controls jointly from the two transverse constraints of each visible ray. Data-derived factors regularize the subsequent unbinned projection fit. The native backend propagates dynamic gradients, including those through density and covariance. The scoring code still integrates the separately warped voxel phantom and evaluates continuous motion independently. Round 4 preserves the extensions to Eq. (8) and the detector history defined above. New receipts, source hashes, the archived solver and the additional feature-aware numerical control are private under `a-controls/r4/`.
