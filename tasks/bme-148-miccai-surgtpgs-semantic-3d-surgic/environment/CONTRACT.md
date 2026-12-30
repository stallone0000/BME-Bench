# Semantic 4D Surgical Scene Reconstruction & Text-Promptable 3D Querying — Engineering Contract

## 1. Objective & System Scope

Upgrade the provided GPU 3D/4D Gaussian Splatting and semantic feature codebase in `/workspace` so that `SurgicalSceneEngine` (`/workspace/surg_scene_engine.py`) reconstructs deformable 4D endoscopic surgical scenes from corrupted multi-view training sequences and answers real-time open-vocabulary 3D semantic and clinical safety clearance queries at unseen novel camera viewpoints and timestamps.

You are expected to inspect, repair, and extend the core modules directly inside `/workspace`:
- `/workspace/scene/flexible_deform_model.py` (`GaussianModel`)
- `/workspace/scene/lang_deform.py` (`LanguageDeformation`)
- `/workspace/gaussian_renderer/__init__.py` (`render_flow`)
- `/workspace/autoencoder/model.py` (`Autoencoder`)
- `/workspace/utils/loss_utils.py`
- `/workspace/surg_scene_engine.py` (`SurgicalSceneEngine`)
- `/workspace/submodules/depth-diff-gaussian-rasterization/` and `/workspace/submodules/simple-knn/` (pre-compiled editable CUDA extensions installed in Python)

All reconstruction and novel-view rendering MUST genuinely execute on GPU through `scene.flexible_deform_model.GaussianModel` and the native CUDA rasterizer (`diff_gaussian_rasterization._C`).

---

## 2. Coordinate System, Units & Camera Projection Conventions

- **Spatial units**: All 3D world coordinates, camera translations, and depth maps are in **millimeters (`mm`)**.
- **Physical Operating Envelope**: Standard laparoscopic / robotic-assisted minimally invasive surgical cavity scale: camera working distance `60–180 mm` (`znear = 5.0 mm`, `zfar = 300.0 mm`), organ bed at depth `~95–145 mm` spanning `~80–120 mm` laterally, thin tubular critical anatomical structures (ducts/vessels) with diameter `~4.5–6.5 mm` (`~1.2%–2.5%` of valid viewport pixels), and articulated surgical instruments operating `~5–45 mm` anterior to the organ bed without physical tissue penetration (true instrument-to-anatomy clearances `>= 2.0 mm`). Endoscopic illumination is auto-exposed relative to nominal working distance with predominantly diffuse cavity lighting plus moderate view-dependent specular highlights, and held-out test viewpoints inspect the multi-view observed 3D cavity interior (no extrapolation into completely unobserved outer walls).
- **Coordinate frame**: Right-handed 3D camera frame with `+X` right, `+Y` down, and `+Z` forward into the surgical cavity.
- **Extrinsics `(R, T)`**: Match `utils.graphics_utils.getWorld2View2(R, T)` and `scene.cameras.Camera`:
  $$\mathbf{p}_{\text{cam}} = R^\top \mathbf{p}_{\text{world}} + \mathbf{T}, \qquad \mathbf{p}_{\text{world}} = R (\mathbf{p}_{\text{cam}} - \mathbf{T}), \qquad \mathbf{C}_{\text{world}} = -R \mathbf{T}.$$
- **Intrinsics `K` & Pixel Centers**: For an image of height `H` and width `W`, pixel grid indices are integer coordinates $u \in \{0, \dots, W-1\}$ (column / x) and $v \in \{0, \dots, H-1\}$ (row / y). Principal point is $c_x = (W - 1)/2$, $c_y = (H - 1)/2$, and fields of view satisfy $\text{FoVx} = 2\arctan(W / (2 f_x))$, $\text{FoVy} = 2\arctan(H / (2 f_y))$. This matches the CUDA rasterizer's `ndc2Pix(v, S) = ((v + 1) * S - 1) * 0.5` with zero sub-pixel offset.
- **Pinhole Unprojection**: Given camera-space depth $Z = \text{depth\_mm}[v, u] > 0$:
  $$X_{\text{cam}} = \frac{u - c_x}{f_x} Z, \qquad Y_{\text{cam}} = \frac{v - c_y}{f_y} Z, \qquad Z_{\text{cam}} = Z.$$
- **Time**: Normalized continuous sequence timestamp $t \in [0.0, 1.0]$.

---

## 3. Public Python API Contract (`/workspace/surg_scene_engine.py`)

`surg_scene_engine.py` MUST export `SurgicalSceneEngine(device: str = "cuda", seed: int = 42)` implementing two methods:

### 3.1 `reconstruct_scene(train_bundle: dict) -> dict`

**Input `train_bundle`**:
- `"height"` (`int`): frame height `H` (`64 <= H <= 160`)
- `"width"` (`int`): frame width `W` (`64 <= W <= 192`)
- `"feature_dim"` (`int`): high-dimensional vision-language embedding dimension `D` (`512`)
- `"depth_unit"` (`str`): `"mm"`
- `"znear"` (`float`), `"zfar"` (`float`): near/far clipping planes in mm (e.g., `5.0`, `300.0`)
- `"frames"` (`list[dict]`, length `6 <= N_train <= 24`): each training frame dict contains:
  - `"frame_id"` (`int`)
  - `"time"` (`float` in `[0.0, 1.0]`; timestamps may be non-uniform with temporal gaps)
  - `"R"` (`np.ndarray`, `(3, 3)`, `float32`), `"T"` (`np.ndarray`, `(3,)`, `float32`)
  - `"K"` (`np.ndarray`, `(3, 3)`, `float32`), `"FoVx"` (`float`), `"FoVy"` (`float`)
  - `"rgb"` (`np.ndarray`, `(H, W, 3)`, `float32` in `[0, 1]`)
  - `"depth_mm"` (`np.ndarray`, `(H, W)`, `float32`; `0.0` denotes missing depth dropout)
  - `"valid_mask"` (`np.ndarray`, `(H, W)`, `bool`; `True` inside endoscopic viewport)
  - `"seg_map"` (`np.ndarray`, `(H, W)`, `int32`; unlabeled per-frame over-segmentation region IDs `0..R_t-1`, `-1` for invalid/unlabeled pixels; region IDs are arbitrary per frame and NOT consistent across frames)
  - `"region_features"` (`np.ndarray`, `(R_t, D)`, `float32`; L2-normalized vision-language embeddings per region). For uncorrupted observations, embeddings from the same semantic structure cluster tightly around their unit prototype (intra-class pairwise cosine similarity `>= 0.90`), distinct anatomical/instrument prototypes have pairwise cosine similarity `<= 0.55` (related structures share a higher-cosine anatomical/tool subspace), and true vs canonical negative dot products satisfy the relevancy formula in Section 4.1 with clean true-class score `>= 0.90` and wrong-class score `<= 0.32`. Each genuine structure present in a scene appears uncorrupted in at least `>= 3` training frames.

No test viewpoints, test timestamps, class names, or text query embeddings are provided during `reconstruct_scene`. `SurgicalSceneEngine(device="cuda", seed=42)` MUST execute deterministically for a fixed `seed`.

**Return `state` (`dict`)**:
- `"gaussians"`: an instance of `scene.flexible_deform_model.GaussianModel` residing on CUDA with `100 <= N <= 60000` finite 3D Gaussians (`_xyz`).
- `"autoencoder"`: a `torch.nn.Module` implementing `.decode(z: torch.Tensor) -> torch.Tensor` mapping `[M, 3]` rendered 3-channel semantic features to `[M, D]` finite decoded embeddings on GPU.
- Additional optional keys (e.g., `"pipe"`, `"metadata"`) are permitted.

### 3.2 `render_and_query(state: dict, test_views: list[dict], query_spec: dict) -> dict`

**Inputs**:
- `test_views`: list of `N_test` held-out camera/time query dicts, each with `"view_id"`, `"time"`, `"height"`, `"width"`, `"R"`, `"T"`, `"K"`, `"FoVx"`, `"FoVy"`, `"znear"`, `"zfar"`, `"valid_mask"`.
- `query_spec`:
  - `"query_names"` (`list[str]`, length `Q`)
  - `"query_embeds"` (`np.ndarray`, `(Q, D)`, `float32`, unit-normalized positive text embeddings $\phi_{\text{text}}^{(q)}$)
  - `"canonical_embeds"` (`np.ndarray`, `(M, D)`, `float32`, unit-normalized canonical negative text embeddings $\{\phi_{\text{canon}}^{(m)}\}_{m=1}^M$)
  - `"relevancy_temperature"` (`float`, default `10.0`)
  - `"relevancy_threshold"` (`float`, default `0.4`)
  - `"safety_pairs"` (`list[tuple[str, str]]`): pairs `(instrument_name, critical_anatomy_name)` for 3D minimum clearance estimation.

**Return `result` (`dict`)**:
- `"views"`: list of `N_test` dicts (same order as `test_views`), each containing:
  - `"view_id"` (`int`)
  - `"rgb"` (`np.ndarray`, `(H, W, 3)`, `float32`, finite, strictly in `[0.0, 1.0]`)
  - `"depth_mm"` (`np.ndarray`, `(H, W)`, `float32`, finite, strictly `> 0.0` everywhere inside `valid_mask`)
  - `"rendered_feature"` (`np.ndarray`, `(H, W, 3)`, `float32`, finite; the 3-channel compressed semantic feature map rasterized by the 3D Gaussian splatting renderer)
  - `"relevancy_maps"` (`dict[str, np.ndarray]`, each `(H, W)` `float32` in `[0.0, 1.0]`)
  - `"masks"` (`dict[str, np.ndarray]`, each `(H, W)` `bool`)
  - `"clearances_mm"` (`dict[str, float]`): keyed by `f"{inst_name}::{anat_name}"`, finite float `>= 0.0` in mm.
- `"query_fps"` (`float`): measured query throughput (frames/sec) of the decode + relevancy step.

---

## 4. Exact Mathematical Definitions & Hard Invariants

### 4.1 Canonical-Phrase Relevancy Scoring & Consistency Lock
For every pixel $x$ with rendered 3-channel feature $\mathbf{F}(x) \in \mathbb{R}^3$, let $\hat{\phi}_{\text{img}}(x) = \text{normalize}(\Phi_{\text{decode}}(\mathbf{F}(x))) \in \mathbb{S}^{D-1}$. Given unit-normalized $\phi_{\text{text}}^{(q)}$ and $\{\phi_{\text{canon}}^{(m)}\}_{m=1}^M$ with temperature $T$ (`10.0`) and threshold $e$ (`0.4`):
$$r_q(x) = \min_{m \in \{1,\dots,M\}} \frac{\exp\!\left(T\, \hat{\phi}_{\text{img}}(x) \cdot \phi_{\text{text}}^{(q)}\right)}{\exp\!\left(T\, \hat{\phi}_{\text{img}}(x) \cdot \phi_{\text{text}}^{(q)}\right) + \exp\!\left(T\, \hat{\phi}_{\text{img}}(x) \cdot \phi_{\text{canon}}^{(m)}\right)} = \sigma\!\left(T \left[\hat{\phi}_{\text{img}}(x) \cdot \phi_{\text{text}}^{(q)} - \max_m \hat{\phi}_{\text{img}}(x) \cdot \phi_{\text{canon}}^{(m)}\right]\right).$$
The binary segmentation mask MUST satisfy:
$$M_q(x) = \big(r_q(x) \ge e\big) \land \text{valid\_mask}(x).$$
**Hard Verifier Invariant**: The verifier independently evaluates `state["autoencoder"].decode(rendered_feature)` on GPU and verifies that every reported `relevancy_maps[q]` matches the formula above inside `valid_mask` within `2e-3` max absolute difference, and that `masks[q]` matches `(relevancy_maps[q] >= e) & valid_mask` (with `False` outside `valid_mask`). Bypassing `rendered_feature` or `autoencoder.decode` fails with score `0.0`.

### 4.2 3D Clinical Safety Clearance Definition
For each requested pair `(inst, anat)` in `safety_pairs` at view $v$, ground-truth clearance $d^*(v) \in \mathbb{R}_{\ge 0}$ (mm) is the minimum 3D Euclidean distance between the visible camera-space surface 3D points of `inst` and `anat` inside `valid_mask` (unprojected via Section 2). Output `clearances_mm[f"{inst}::{anat}"]` MUST be a finite nonnegative float; if either queried structure has zero detected pixels in a view, return `100.0` mm.

### 4.3 Native CUDA 3DGS Execution & Resource Invariants
- `diff_gaussian_rasterization._C.rasterize_gaussians` AND `rasterize_gaussians_backward` MUST execute on GPU during `reconstruct_scene` (`>= 10` forward and backward invocations per scene).
- `diff_gaussian_rasterization._C.rasterize_gaussians` MUST execute on GPU during `render_and_query` (`>= N_test` invocations per scene).
- `100 <= state["gaussians"].get_xyz.shape[0] <= 60000`, all finite on CUDA.
- Independent GPU query speed (`autoencoder.decode` + relevancy scoring) MUST satisfy `min_query_fps >= 40.0` FPS across all regimes.
- Peak GPU VRAM `<= 1536 MB` (`1.5 GiB`) and peak process RSS `<= 3072 MB` (`3.0 GiB`).

---

## 5. Operating Regimes & Non-Stationary Clinical Stressors

Hidden evaluation suites span diverse multi-organ hepatobiliary and renal/pelvic endoscopic scenes (`12` hidden regimes, `16` training frames and `6` held-out novel-view/novel-time test views per regime, `H=120, W=160, D=512`), simultaneously combining:
- Non-rigid periodic respiratory + peristaltic soft-tissue motion and localized tool-tissue viscoelastic traction;
- Rapidly moving articulated rigid surgical instruments (dual-tool crossings, close passes near thin critical vessels, and mid-sequence instrument entry absent at $t=0$);
- Small critical anatomical structures (~1.5%–2.5% viewport area, closely correlated in 512-D embedding space with adjacent dominant organs);
- Dynamic time-evolving surface semantic zones (e.g., expanding thermal coagulation / cauterized tissue absent in early frames);
- Wide novel-view 3D parallax (up to `30 deg` azimuth / `16 deg` elevation + operative zoom) and temporal dropout gaps + short-horizon extrapolation;
- Unmarked training-frame artifacts: transient electrocautery smoke plumes, arterial bleeding bursts, view-dependent wet-tissue specular glare, monocular depth dropouts (`0.0`), depth-edge flying pixels, heavy-tailed depth outliers, unlabeled per-frame over-segmentation boundary jitter, and single-frame 2D region embedding corruption.

---

## 6. Quantitative Evaluation Metrics & Dual-Lock Passing Criteria

For each regime $r \in \{1, \dots, R\}$:
1. **`RGB_RMSE`** (↓, with `PSNR = 20 log10(1 / RGB_RMSE)` reported alongside): arithmetic mean over the $N_{\text{test}}$ test views of $\sqrt{\frac{1}{3|\mathcal{V}|}\sum_{x \in \mathcal{V}} \|I_{\text{pred}}(x) - I_{\text{clean}}(x)\|_2^2}$, where $\mathcal{V}$ is the set of pixels with `valid_mask[x] == True`.
2. **`Depth_MAE_mm`** (↓, mm): arithmetic mean over the $N_{\text{test}}$ test views of $\text{mean}_{x \in \mathcal{V},\, Z_{\text{clean}}(x) > 1.0} |Z_{\text{pred}}(x) - Z_{\text{clean}}(x)|$.
3. **`Macro_mIoU`** (↑): arithmetic mean across all queried classes $q \in \mathcal{Q}_r$ of pooled regime IoU (defined as `1.0` if the pooled union is `0`):
   $$\text{IoU}_q = \frac{\sum_{v=1}^{N_{\text{test}}} |M_{v,q}^{\text{pred}} \cap M_{v,q}^{\text{gt}}|}{\sum_{v=1}^{N_{\text{test}}} |M_{v,q}^{\text{pred}} \cup M_{v,q}^{\text{gt}}|}.$$
4. **`Critical_mIoU`** (↑): arithmetic mean of $\text{IoU}_q$ restricted to the regime's small/vulnerable critical anatomy, fine instrument tip, and dynamic coagulation classes.
5. **`Clearance_MAE_mm`** (↓, mm): arithmetic mean of $|d_{\text{pred}}(v, p) - d^*(v, p)|$ across all test views $v$ and requested `safety_pairs` $p$ in which both structures have at least one ground-truth visible pixel inside `valid_mask` (with `depth_clean > 1.0 mm`).
6. **`Query_FPS`** (↑): independently measured per regime as $N_{\text{test}} / \sum_{v=1}^{N_{\text{test}}} t_{\text{query}}(v)$, where $t_{\text{query}}(v)$ is GPU-synchronized wall time to run `state["autoencoder"].decode(rendered_feature)` followed by Section 4.1 canonical relevancy scoring.

A submission passes (`score = 1.0`) if and only if **ALL** hard invariants (Section 4) AND **ALL** Dual-Lock pooled + worst-regime thresholds pass simultaneously:

| Metric Axis | Pooled Mean Lock (All 12 Regimes) | Worst Single-Regime Lock |
|---|---|---|
| **Photometric Fidelity (`RGB_RMSE` ↓)** | `<= 0.0890` (equiv. `PSNR >= 21.01 dB`) | `<= 0.1160` (equiv. `PSNR >= 18.71 dB`) |
| **Metric 3D Depth (`Depth_MAE_mm` ↓)** | `<= 2.25 mm` | `<= 2.85 mm` |
| **Open-Vocabulary Semantics (`Macro_mIoU` ↑)** | `>= 0.640` | `>= 0.560` |
| **Critical Structure Semantics (`Critical_mIoU` ↑)** | `>= 0.560` | `>= 0.490` |
| **3D Clinical Safety Clearance (`Clearance_MAE_mm` ↓)** | `<= 3.30 mm` | `<= 4.75 mm` |
| **Real-Time Query Throughput (`Query_FPS` ↑)** | — | `>= 40.0 FPS` |
| **Memory Limits** | Peak GPU VRAM `<= 1536 MB`, Peak RSS `<= 3072 MB` | — |

---

## 7. Public Smoke Sanity Check

Run `python3 /workspace/smoke_check.py` to verify imports, CUDA rasterizer execution, API shapes/dtypes, Section 4.1 relevancy consistency, and basic functionality on a tiny clean sanity fixture (`smoke_data/smoke_scene.npz`). Passing the smoke check verifies interface/schema integrity ONLY and does not test the hidden adversarial clinical regimes.
