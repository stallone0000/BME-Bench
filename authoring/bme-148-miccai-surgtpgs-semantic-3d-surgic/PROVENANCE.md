# Provenance Record — `bme-148-miccai-surgtpgs-semantic-3d-surgic`

> **PRIVATE AUTHORING RECORD** — NEVER copy or reference inside `tasks/bme-148-miccai-surgtpgs-semantic-3d-surgic/`.

## Paper Citation
- **Title**: SurgTPGS: Semantic 3D Surgical Scene Understanding with Text Promptable Gaussian Splatting
- **Authors**: Yiming Huang, Long Bai, Beilei Cui, Kun Yuan, Guankun Wang, Mobarak I. Hoque, Nicolas Padoy, Nassir Navab, Hongliang Ren
- **Venue**: MICCAI 2025 (arXiv:2506.23309v2, Jul 2025)
- **Paper URL**: `https://arxiv.org/pdf/2506.23309.pdf`
- **Official Repository**: `https://github.com/lastbasket/surgtpgs`
- **Pinned Commit SHA**: `931f12767c4965cd241996e05e4581d60e3f255d`
- **License**: MIT License (upstream repository); Gaussian Splatting / PlenOctree derived utility modules cleaned and anonymized for benchmark task packaging.

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Equation / Mechanism | Upstream Repo File(s) | Role in Task Environment |
|---|---|---|
| Sec. 2.1, Eq. (1): Deformable 3D Gaussian Splatting & Flexible Deformation Modeling (FDM) $\psi(t; \Theta) = \sum_{j=1}^{B} \omega_j \tilde{b}(t; \theta_j, \sigma_j)$ for $\mu', r', s'$ | `scene/flexible_deform_model.py` (`GaussianModel.gaussian_deformation`, `GaussianModel.deformation`, densify/prune/SH/covariance), `arguments/__init__.py` (`FDMHiddenParams`) | Core 4D Gaussian scene model in `/workspace/scene/flexible_deform_model.py` |
| Sec. 2.1: Differentiable 3D Gaussian Projection, EWA Splatting & Alpha-Blended Color/Depth Rasterization | `submodules/depth-diff-gaussian-rasterization/` (`cuda_rasterizer/{forward.cu, backward.cu, rasterizer_impl.cu, auxiliary.h}`, `rasterize_points.cu`, `diff_gaussian_rasterization/__init__.py`), `gaussian_renderer/__init__.py` (`render_flow`) | Compiled native CUDA extension on NVIDIA GB10 ARM64 + `/workspace/gaussian_renderer/__init__.py` on the critical hot path |
| Sec. 2.1: Spatial 3D Point-Cloud Scale Initialization & Spatial Neighborhood Queries | `submodules/simple-knn/` (`simple_knn.cu`, `spatial.cu`, `ext.cpp`) | Compiled native CUDA extension (`simple_knn._C.distCUDA2`) used by `GaussianModel.create_from_pcd` and spatial regularization |
| Sec. 2.2, Eq. (2): 3D Semantic Feature Learning & Dimensionality-Compression Autoencoder $\Phi = (\Phi_{\text{encode}}, \Phi_{\text{decode}})$ (`512 -> 3 -> 512`, L2-normalized embeddings) | `autoencoder/model.py` (`Autoencoder`), `autoencoder/train.py` | `/workspace/autoencoder/model.py` compressing 512-D vision-language region embeddings to 3-channel splattable Gaussian semantic features and decoding rendered 3-channel features back to unit-norm 512-D space |
| Sec. 2.2, Eq. (3): Semantic-Aware Deformation Tracking $f' = f + g(\text{Concat}(f, t)) \cdot \beta$, $\beta = (1 + \exp(-\delta \psi(t; \Theta_f)))^{-1}$ | `scene/lang_deform.py` (`LanguageDeformation`), `scene/flexible_deform_model.py` (`GaussianModel.deformation`), `gaussian_renderer/__init__.py` (`render_flow` dual RGB + semantic rasterization) | `/workspace/scene/lang_deform.py` + `scene/flexible_deform_model.py` tracking time-varying semantic feature evolution |
| Sec. 2.2, Eq. (4): Open-Vocabulary Text-Promptable 3D Surgical Querying & Canonical-Phrase Relevancy Scoring $\text{score} = \min_i \text{softmax}(10 \cdot [\phi_{\text{img}}\cdot\phi_{\text{text}}, \phi_{\text{img}}\cdot\phi_{\text{canon}}^i])_0$, $M_{\text{query}} = (\text{score} \ge 0.4)$ | `preprocess_fine.py` (`OpenCLIPNetwork.get_relevancy`), `eval_fine.py` (decode + threshold 0.4 + mIoU/PSNR/SSIM/FPS evaluation) | Exact open-vocabulary query scoring & real-time FPS contract in `CONTRACT.md` and `/workspace/surg_scene_engine.py` |
| Sec. 2.2, Eqs. (5)–(6): Semantic Region-Aware Optimization ($L_{RS} = \sum_{|l|>1000} \sum_{(i,j)\in l} |F_{ij} - \text{mean}(F_l)|$, photometric L1, inverse-depth L1, semantic feature L1, TV losses) | `utils/loss_utils.py` (`l1_loss`, `TV_loss`, `region_smooth_loss`, `ssim`), `train.py` (`scene_reconstruction`), `utils/image_utils.py` (`psnr`) | `/workspace/utils/loss_utils.py` + `/workspace/surg_scene_engine.py` |
| Sec. 1 & Sec. 3: Surgical Camera Geometry, Endoscopic Pinhole Projection & Intra-Operative Challenges (bleeding, smoke, specular glare, soft-tissue motion, tool occlusion, rare critical anatomy) | `scene/cameras.py` (`Camera`, `MiniCam`), `utils/graphics_utils.py` (`getWorld2View2`, `getProjectionMatrix`, `getProjectionMatrix2`, `fov2focal`), `utils/general_utils.py`, `utils/sh_utils.py`, `scene/regulation.py` | Cleaned upstream camera/math utilities in `/workspace/scene/` and `/workspace/utils/`, plus deterministic physical 3D surgical cavity regimes for evaluation |

## Real Upstream Defects Retained in Starter Code (Non-Trivial Engineering Fixes Required)
1. `scene/flexible_deform_model.py`: `FDMHiddenParams.ch_num = 10` aliases scale channels `7:10` with semantic deformation channels when `include_feature=True`; `gaussian_deformation` uses `len(self._xyz)` instead of masked subset length; `init_param = 0.01` with `exp(-exponent**2)` creates razor-thin temporal spikes that collapse between training timestamps.
2. `utils/loss_utils.py`: `region_smooth_loss` converts 3-channel features to scalar grayscale and takes a single scalar mean across all 3 channels (`img[region_mask.repeat(3,1,1)].mean()`), collapsing distinct 3-channel semantic vectors and failing on noisy/continuous ground-truth maps.
3. `gaussian_renderer/__init__.py` & `cuda_rasterizer/forward.cu`: raw rasterized `depth = sum(z_i * alpha_i * T_i)` is unnormalized by accumulated opacity `1 - T_final`, biasing metric depth low at boundaries and oblique novel views, and `backward.cu` does not backpropagate `dL_depth` directly into camera-Z position of `means3D`.
4. `autoencoder/model.py` / compression pipeline: uniform pixel/region compression collapses rare small critical surgical structures (`Cystic Duct`, `Hepatic Vein`, `Renal Artery`, `Ureter`) onto nearby dominant tissue embeddings, and alpha-blending across depth boundaries induces false-positive class hallucinations.
