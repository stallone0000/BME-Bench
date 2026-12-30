# Provenance & Paper-to-Repo Grounding (PRIVATE — DO NOT COPY TO `tasks/`)

- **Task ID**: `bme-156-miccai-doserad2026-task-3-proton-d`
- **Subdomain**: `T10_TDST` (Theme 10: Therapeutic and Diagnostic Technologies)
- **Target Stack**: `physics-robotics` (`bmebench-base-physics-robotics:arm64`)
- **Paper Title**: *A Factorised 3D U-Net in the Beamlet Frame for Proton Pencil-Beam Dose Calculation on CT*
- **Author**: Maxim Braunsburger (Radiotherapy Optimization, Division of Medical Physics in Radiation Oncology, German Cancer Research Center (DKFZ) & Heidelberg University)
- **Venue / Year**: MICCAI 2026 (DoseRAD2026 Challenge Task 3: Proton Dose on CT)
- **Paper URL**: `https://raw.githubusercontent.com/maximfyn/beamlet-frame-proton-dose/main/docs/method_description.pdf`
- **Official Upstream Repository**: `https://github.com/maximfyn/beamlet-frame-proton-dose`
- **Pinned Commit SHA**: `c40068ca0780e0406be8ff5011f1520b8abfb2c7`
- **License**: Apache-2.0 for source code; BSD-3-Clause for Generic proton machine Bragg/double-Gaussian lateral tables in `models/bragg_generic.npz`; CC BY-NC 4.0 for the 10-anchor HU-to-density `hlut` array.

## Paper Sections / Equations / Algorithms ↔ Upstream Repository Files Mapping

| Paper Section / Equation / Mechanism | Upstream Repo File(s) | How Used in Benchmark Task |
|---|---|---|
| **§2.1 Ray-aligned beamlet frame** (orthonormal frame from `ray_source`/`ray_target` with `lat_v = world z`, fixed cuboid anchored where box first enters body `HU > -500`, sub-voxel z-phase offset) | `models/geometry.py` (`BeamletGrid`, `VolumeGeometry`, `beam_frame`, `_first_depth_reaching_volume`, `find_entry_depth_box`, `_box_index_bounds`) & `models/geometry_torch.py` (`grid_points_world`, `find_entry_depth_box`) | Direct hot-path geometry module; CPU/GPU exact entry-walk parity and coordinate transformations. |
| **§2.1 Analytic Bragg depth-dose prior & 10-anchor HLUT** (HU → density piecewise-linear table integrated along ray → WEPL lookup on Generic machine 114-energy curves, zero-masked outside body, double-Gaussian lateral scattering/nuclear halo) | `models/physics.py` (`load_bragg_table`, `load_lateral_table`, `relative_stopping_power`, `build_bragg_channel`, `build_lateral_prior`, `build_bragg_idd_prior`) & `models/bragg_generic.npz` (anonymized metadata, bit-identical physics tables) | Direct hot-path proton physics module; extended with deterministic GPU heterogeneous multi-subspot pencil-beam superposition to capture rib/lung/air-pocket range mixing. |
| **§2.1 Sub-voxel pre-compensation inverse problem** ($\min_{x \ge 0} \|Rx - d\|_2^2$, Landweber iteration $x_{k+1} = \max(0, x_k + \omega S(d - Rx_k))$ removing resampling/render round-trip floor while keeping target physically regular) | `models/geometry_torch.py` (`_sample_trilinear`, `render_coordinates`, `render_block`, `render_to_volume`, `precompensate`) & `tests/reference_scipy.py` | Core Stage-1 inverse-problem engine on GPU; upgraded beyond approximate-adjoint Landweber to exact-adjoint regularized pre-compensation clearing competing MAE/IDD/coherent-bias/regularity Pareto axes. |
| **§2.2 Post-processing: filled per-slice body contour & float64-safe minimum cutoff clamp** (closing internal air pockets such as trachea/bowel gas while dropping external FOV padding; float32-vs-float64 cutoff margin `CUTOFF_MARGIN`) | `models/geometry.py` (`body_contour`) & `models/predictor.py` (`DosePredictor`, `BeamletRequest`, `clamp_threshold`, `apply_cutoff_policy`, `block_window`, `FramePool`) | Direct hot-path clinical inference & masking invariants verified per beamlet and during composed plan evaluation. |
| **§2.3 & §3.3 Rendered-frame coherent bias moments** ($m_k = \sum r t^k / \sum t^k$ for $k=1,2,3$ driving composed-plan DVH offset when beamlets sum) | `scripts/train/train_doserad.py` (`conditional_bias_loss`, `rendered_bias_loss`) | Direct evaluation metric on Part I (`coherent_bias`) coupling per-beamlet pre-compensation accuracy to composed-plan DVH fidelity. |
| **§2.4 & §3.1–3.3 Level-1 & Level-2 clinical evaluation** (masked beam MAE, normalised RMS IDD distance via 2D rotated integration, composed-plan DVH over PTV $D_{98\%}/V_{95\%}$ and nearest OARs, delivery latency) | `evaluation/metrics.py` (`masked_beam_mae`, `compute_idd_curve`, `idd_curve_distance`, `beam_direction`, `aggregate_plan`, `aggregate_cohort`) | Exact Level-1 metrics preserved verbatim (provenance stripped); extended in Part II (`models/planner.py`) to full robust deliverable IMPT plan optimization with worst-case PTV $D_{98\%}$/homogeneity, serial OAR $D_{1\%}$, non-convex parallel OAR $V_{D_{\text{thr}}}$, semi-continuous minimum-MU, and energy-layer delivery-time sparsity. |

## Strong-Fit Gate Assessment

- **PASS**: Repo contains 56 substantive Python modules (~3,500+ LOC of core radiotherapy geometry, CUDA/PyTorch trilinear interpolation, inverse pre-compensation, proton Bragg/double-Gaussian physics with tracked `models/bragg_generic.npz`, clinical predictor, and official evaluation metrics).
- Runs 100% offline and deterministically on DGX Spark ARM64 + NVIDIA GB10 GPU within `< 1.0 GiB` VRAM and `< 2.0 GiB` total RAM+VRAM, requiring zero external dataset downloads or stochastic multi-day neural weight training.
