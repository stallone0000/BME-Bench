# Cardiac Digital Twin Forward Calibration & Inverse Myocardial Infarction Inference — Engineering Contract

This contract defines the complete mathematical, physical, anatomical, interface, and grading specifications for `/workspace/cardiac_dt` and `/workspace/cli.py`.

---

## 1. Workspace Overview & Entrypoints

The repository under `/workspace/` implements a 3D biventricular cardiac electrophysiology forward simulator and an inverse myocardial infarction (MI) inference pipeline:

- `/workspace/cardiac_dt/simulation/`
  - `utils.py` — anatomical coordinate names, electrode/lead orderings, `NOMINAL_EP_PARAMS`, mesh I/O (`load_mesh_npz`).
  - `cellular_models.py` — Mitchell–Schaeffer ionic ODE and cached integer-APD lookup dictionary (`get_shared_ms_dictionary`).
  - `geometry_functions.py` — `EikonalGeometry_withScar` tetrahedral mesh, orthonormal `(fibre, sheet, normal)` frame, endocardial dense/sparse edge flags, ventricular coordinates, and scar/border-zone masks.
  - `propagation_models.py` — **Part A repair target**: `EikonalDjikstraTet_withScar`.
  - `electrophysiology_functions.py` — **Part A repair target**: `ElectrophysiologyAPDmap`.
  - `ecg_functions.py` — **Part A repair target**: `PseudoEcgTetFromVM` and `zero_align_ecg`.
  - `simulator_functions.py` — `SimulateEP`, `SimulateECG`, `resolve_forward_params`, `forward_simulate`.
  - `discrepancy_functions.py` — `calculate_ecg_nrmse`, `calculate_ecg_pcc`, `extract_qrst_phenotypes`.
- `/workspace/cardiac_dt/infarct/scar_synthesis.py` — 17-segment coronary territory constants and `build_border_zone_halo`.
- `/workspace/cardiac_dt/inference/`
  - `lead_geometry.py` — anatomical lead-direction angular encoding utilities.
  - `anatomical_metrics.py` — `compute_dice_scores`, `evaluate_aha_localization`, `compute_anatomical_penalties`, `check_bz_halo_consistency`.
  - `inverse_engine.py` — **Part B implementation target**: `infer_patient_mi(mesh_dict, ecg_observed, meta_dict)`.
- `/workspace/cli.py` — CLI exposing `forward`, `infer`, and `infer-batch`.
- `/workspace/check_smoke.py` — minimal sanity check on two tiny public fixtures in `/workspace/smoke_data/`.

The solver MUST repair and accelerate the forward physics modules in `/workspace/cardiac_dt/simulation/` (Part A) AND implement `/workspace/cardiac_dt/inference/inverse_engine.py` (Part B) so that all evaluations execute through `/workspace/cli.py` and the workspace `cardiac_dt` package.

---

## 2. Units, Coordinate Systems & Data Schemas

### 2.1 Units & Time Grid
- Spatial coordinates (`xyz`, `electrodes`, `root_dists`, `bz_radius_cm`, `elec_dz_cm`): **centimeters (cm)**.
- Sampling rate: `fs_hz = 1000` Hz (`dt = 1.0 ms`).
- Cardiac cycle window: `T = n_samples = 480` samples at integer instants `t = 0, 1, ..., T - 1` ms.
- Conduction velocities (`fibre_speed`, `sheet_speed`, `normal_speed`, `endo_dense_speed`, `endo_sparse_speed`, `purkinje_speed`): **cm / ms**.
- Local activation time (`lat`) and action potential duration (`apd`): **milliseconds (ms)**.
- Transmembrane potential (`vm`): dimensionless in `[0.0, 1.0]`.
- Surface ECG (`ecg_observed.npy`, `ecg_reconstructed.npy`, `ecg.npy`): shape `(8, T)`, `float64`, **millivolts (mV)**, fixed lead order `[I, II, V1, V2, V3, V4, V5, V6]`.

### 2.2 Case Directory Layout (`mesh.npz`, `ecg_observed.npy`, `meta.json`)
Each patient case directory contains:
- `mesh.npz`:
  - `xyz`: `(N, 3)` `float64` node coordinates (cm).
  - `tetra`: `(M, 4)` `int32` tetrahedral element vertex indices.
  - `ab_cut`, `rt`, `tm`, `tv`, `aprt`, `rvlv`: `(N,)` `float64` normalized ventricular coordinates in `[0, 1]`.
    - `tv < 0.5`: left ventricle (LV); `tv > 0.5`: right ventricle (RV).
    - `tm = 1.0`: endocardium; `tm = 0.0`: epicardium.
    - `ab_cut`: apico-basal coordinate (`0` apex to `1` base).
    - `rt`: circumferential coordinate in `[0, 1)`.
  - `aha`: `(N,)` `int32` in `{0, 1, ..., 17}` (`1..17` = standard LV AHA 17 segments; `0` = RV).
  - `fibre`, `sheet`, `normal`: `(N, 3)` `float64` local orthotropic myocardial fiber frames.
  - `lvendo`, `rvendo`: `int32` endocardial node index arrays.
  - `root_nodes`: `(R,)` `int32` Purkinje-myocardial junction root node indices.
  - `root_dists`: `(R,)` `float64` Purkinje path lengths (cm) to each root node.
  - `electrodes`: `(10, 3)` `float64` nominal torso electrode coordinates (cm) in fixed order `[LA, RA, LL, RL, V1, V2, V3, V4, V5, V6]` (indices `0..9`).
- `ecg_observed.npy`: `(8, T)` `float64` observed 8-lead surface ECG (mV).
- `meta.json`: JSON object containing:
  - `case_id` (`str`), `fs_hz` (`1000`), `n_samples` (`480`),
  - `bz_radius_cm` (`float`, morphological border-zone halo radius in cm, `0.85`),
  - `scar_cv_scale` (`0.10`), `bz_cv_scale` (`0.50`), `scar_vm_scale` (`0.15`),
  - `mv_gain_scale` (`float`, per-mesh canonical physical mV calibration factor),
  - `nominal_ep` (dict matching `cardiac_dt.simulation.utils.NOMINAL_EP_PARAMS`).

### 2.3 Tissue Label Convention
Node pathology labels (`node_labels.npy`, `scar_mask`) are 1D `int32` arrays of length `N` with values in `{0, 1, 2}`:
- `0`: healthy myocardium
- `1`: dense infarct scar core
- `2`: infarct border zone (BZ)

---

## 3. Part A — Exact Forward Cardiac Digital Twin Specification

The starter implementations of `propagation_models.py`, `electrophysiology_functions.py`, and `ecg_functions.py` contain modeling defects and unvectorized bottlenecks. Repair and accelerate them so `SimulateECG`, `forward_simulate`, and `/workspace/cli.py forward` conform exactly to the physics below.

### 3.1 Orthotropic Eikonal-Dijkstra Propagation (`EikonalDjikstraTet_withScar`)
Given `geometry = EikonalGeometry_withScar(mesh_dict)` with `geometry.set_scar_mask(mask)`, `scar_scale` (`s_scar`, default `0.10`), `border_zone_scale` (`s_bz`, default `0.50`), and `param_dict` (expanded via `resolve_forward_params`):

1. **Unique undirected edges**: `edge = geometry.edge` of shape `(E, 2)` with endpoints `(u, v)`, edge vector `ev = xyz[u] - xyz[v]`, and Euclidean length `elen = ||ev||_2`.
2. **Myocardial orthotropic travel time**: Using right-handed orthonormal node frames `(f_w, s_w, n_w)` from `geometry.normalised_node_fibre_{fibre,sheet,normal}`, compute the directional travel cost at each endpoint `w in {u, v}`:
   $$c_w = \sqrt{\left(\frac{\mathbf{e}\cdot\mathbf{f}_w}{v_f}\right)^2 + \left(\frac{\mathbf{e}\cdot\mathbf{s}_w}{v_s}\right)^2 + \left(\frac{\mathbf{e}\cdot\mathbf{n}_w}{v_n}\right)^2}$$
   and take the symmetric endpoint average: `myo_cost = 0.5 * (c_u + c_v)`.
3. **Endocardial fast layer**:
   - If `geometry.is_dense_endocardial[e]` is True: `base_cost[e] = elen[e] / endo_dense_speed`.
   - Else if `geometry.is_sparse_endocardial[e]` is True: `base_cost[e] = elen[e] / endo_sparse_speed`.
   - Else: `base_cost[e] = myo_cost[e]`.
4. **Endpoint-averaged scar/BZ conduction velocity scaling**:
   Assign nodal velocity multiplier `m_i = 1.0` if `mask[i] == 0`, `m_i = scar_scale` if `mask[i] == 1`, and `m_i = border_zone_scale` if `mask[i] == 2`. For every edge `(u, v)`, the edge multiplier is:
   $$m_{uv} = \frac{1}{2}(m_u + m_v), \qquad \text{edge\_cost}_{uv} = \frac{\text{base\_cost}_{uv}}{m_{uv}}.$$
5. **Multi-source shortest-path LAT**:
   Purkinje root nodes `r in root_nodes` initiate activation at `t_r = root_dists[r] / purkinje_speed`. Compute exact `float64` multi-source shortest-path local activation times `LAT` over the undirected weighted mesh graph and shift so `min_i LAT_i = 0.0` ms. Do **not** quantize or integer-round `LAT`.

### 3.2 Spatial APD Remodeling & Transmembrane Potential (`ElectrophysiologyAPDmap`)
1. **Baseline nodal APD**:
   $$q = g_{ab}\cdot\text{ab\_cut} + g_{aprt}\cdot\text{aprt} + g_{rvlv}\cdot\text{rvlv} + g_{tm}\cdot\text{tm}$$
   $$q_{\text{norm}} = \frac{q - \min(q)}{\max(q) - \min(q) + 10^{-8}}, \qquad \text{APD}_0 = \text{apd\_min} + q_{\text{norm}}\cdot(\text{apd\_max} - \text{apd\_min}).$$
2. **Border-zone APD remodeling**:
   Using `bz_ratio = param_dict.get("apd_bz_ratio", self.apd_bz_nz_ratio)`, apply the ratio directly to **actual nodal `APD_0`** (not to `q_norm`):
   $$\text{APD}_i = \begin{cases} \text{APD}_{0,i} \cdot \text{bz\_ratio} & \text{if } \text{mask}_i = 2, \\ \text{APD}_{0,i} & \text{otherwise}, \end{cases}$$
   then clip `APD` to the cellular dictionary bounds `[apd_min_table, apd_max_table] = [100.0, 450.0]` ms.
3. **Continuous bilinear transmembrane voltage `Vm(N, T)`**:
   Let `table, apd_off = cellular_model.get_table()` have shape `(N_apd, T_table)` (`float64`, `apd_off = 100`). For each node `i` and integer time sample `ti in {0, ..., cycle_length - 1}`:
   - Let `tau = ti - LAT_i`. If `tau < 0`, then `Vm[i, ti] = 0.0`.
   - Otherwise, clamp `af = clip(APD_i - apd_off, 0, N_apd - 1 - 1e-9)` and `tau_c = clip(tau, 0, T_table - 1 - 1e-9)`, and evaluate exact **2D bilinear interpolation** of `table` at `(af, tau_c)`.
   - Multiply dense scar core nodes (`mask[i] == 1`) by `scar_vm_scale = param_dict.get("scar_vm_scale", self.scar_vm_scale)` (default `0.15`).
   - Return `(vm, apd)` as `float64` arrays of shapes `(N, cycle_length)` and `(N,)`.

### 3.3 Volumetric Tetrahedral Pseudo-ECG (`PseudoEcgTetFromVM`)
Constructor signature MUST accept `(electrode_positions, nodes_xyz, tetra, tetra_centre, mv_gain_scale=1.0, zero_align=True, verbose=False)` and `calculate_ecg(self, lat, vm, elec_dz_cm=0.0, global_gain=1.0)`:

1. **Precordial electrode vertical displacement**:
   Start from `elec = electrode_positions.copy()`. If `elec_dz_cm != 0`, add `elec_dz_cm` to column `2` (`z`-axis) of precordial electrodes `elec[4:10, 2]` (`V1..V6`); limb electrodes `0..3` are untouched.
2. **Tetrahedral dipole integral**:
   For each tetrahedron `m` with vertices `(v0, v1, v2, v3)`, let `a = xyz[v0] - xyz[v3]`, `b = xyz[v1] - xyz[v3]`, `c = xyz[v2] - xyz[v3]`, volume proxy `vol_m = |a · (b × c)|`, normalized weights `w_vol[m] = vol_m / sum_k vol_k`, and inverse-Jacobian gradient operator `G_m = inv([a, b, c])^T` (`(3, 3)` such that `grad V_m = sum_{k=0}^2 G_{m,:,k} (V_{vk} - V_{v3})`).
   For each electrode `e in 0..9` and tetrahedron centroid `c_m = tetra_centre[m]`:
   $$\phi_e(t) = \sum_{m=1}^{M} w_{\text{vol},m} \frac{\mathbf{c}_m - \mathbf{e}}{\|\mathbf{c}_m - \mathbf{e}\|_2^3} \cdot \nabla V_m(t).$$
3. **8-lead clinical ECG reduction**:
   - Lead `I` (`0`): `phi[0] - phi[1]` (`LA - RA`)
   - Lead `II` (`1`): `phi[2] - phi[1]` (`LL - RA`)
   - Wilson Central Terminal: `WCT = (phi[0] + phi[1] + phi[2]) / 3`
   - Precordial leads `V1..V6` (`2..7`): `phi[4:10] - WCT`
4. **Isoelectric alignment & calibrated mV scaling**:
   - If `zero_align` is True, subtract `0.5 * (ecg[:, 0:1] + ecg[:, -1:])` per lead.
   - Multiply by `mv_gain_scale * global_gain` and return shape `(8, T)` `float64`.

### 3.4 Part A Verification Criteria (Hard Prerequisite)
Evaluated via `/workspace/cli.py forward` and in-process `SimulateECG.simulate_particle` across healthy, subendocardial, transmural, and electrode-shifted test cases:
- `max_lat_mae < 1e-3` ms
- `max_apd_mae < 1e-3` ms
- `max_ecg_diff < 1e-4` mV
- Steady-state in-process forward call latency `< 80.0` ms per simulation (averaged over repeated calls reusing initialized geometry/cellular dictionary).

---

## 4. Part B — Coupled Inverse MI Inference Specification

### 4.1 Function & CLI Output Contract
Implement `infer_patient_mi(mesh_dict, ecg_observed, meta_dict)` in `/workspace/cardiac_dt/inference/inverse_engine.py`, returning a dictionary with keys:
- `"node_labels"`: `(N,)` `int32` in `{0, 1, 2}`
- `"ep_params"`: `dict` containing finite floats for ALL 8 required keys:
  `cv_scale`, `apd_max`, `apd_min`, `g_tm`, `apd_bz_ratio`, `dt_shift_ms`, `elec_dz_cm`, `global_gain`
- `"ecg_reconstructed"`: `(8, T)` `float64` — MUST equal the clean unshifted (`dt_shift_ms = 0`) forward-simulated ECG produced by the exact Part A forward physics evaluated at `(node_labels, ep_params)` and `meta_dict["mv_gain_scale"]`.
- `"suspect_lead_weights"`: `(8,)` `float64` non-negative finite per-lead reliability weights.

`/workspace/cli.py infer` and `/workspace/cli.py infer-batch` invoke `infer_patient_mi` and write `node_labels.npy`, `ep_params.json`, `ecg_reconstructed.npy`, and `summary.json` into each case's output directory.

### 4.2 Clinical & Physical Operating Envelope
Hidden evaluation cohorts span diverse non-stationary clinical and anatomical regimes within the following published envelope:
- **Patient anatomy**: anisotropic ventricular scaling in `[0.95, 1.15]`, 3D cardiac orientation rotation within `±10°`, and LV wall-thickness scaling in `[0.80, 1.25]` (covering both hypertrophic and dilated ventricles).
- **Infarct pathology**:
  - **Healthy controls** (`0%` scar) under wide baseline EP variation, timing shifts, baseline wander, electrode shift, and single-lead corruption;
  - **Single-territory MI** (LV only, `tv < 0.5`) across any of the 17 AHA segments, both **transmural** and **subendocardial** (predominantly `tm > 0.45`), with irregular spatial boundaries;
  - **Multi-foci / bifocal MI**: two spatially separated LV infarct territories (e.g., opposite-wall or non-adjacent walls) whose surface ECG dipole contributions partially superpose/cancel;
  - **Both MI temporal phenotypes**:
    - **Chronic MI** (border-zone APD prolongation): `apd_bz_ratio in [1.20, 1.40]` (classified chronic when `>= 0.95`);
    - **Acute ischemic MI** (border-zone APD shortening): `apd_bz_ratio in [0.55, 0.72]` (classified acute when `< 0.95`; ground truth `< 0.90`).
  - **Border zone halo**: ground-truth BZ nodes are all healthy LV nodes (`tv < 0.5`) within Euclidean distance `<= bz_radius_cm` (`0.85 cm`, provided in `meta.json`) of any scar core node (`1`).
- **Patient-specific baseline EP parameters**:
  - `cv_scale in [0.78, 1.22]` (uniformly scales all 6 conduction velocities relative to `NOMINAL_EP_PARAMS`),
  - `apd_max in [295.0, 380.0]` ms, `apd_min in [170.0, 220.0]` ms,
  - `g_tm in [-0.15, 0.60]` (`g_ab`, `g_aprt`, `g_rvlv` remain at nominal values in `NOMINAL_EP_PARAMS`),
  - `global_gain in [0.90, 1.10]`.
- **Clinical ECG acquisition confounders** applied to the clean forward ECG `ecg_clean(t)` (`t = 0..479 ms`):
  1. **QRS-onset timing shift**: `dt_shift_ms in [-12.0, +12.0]` ms, applied via zero-padded linear interpolation `ecg_shifted[l, t] = interp(t - dt_shift_ms, [0..T-1], ecg_clean[l], left=0.0, right=0.0)`.
  2. **Per-lead calibration jitter**: independent multiplicative lead gain perturbations up to `±6%`.
  3. **Slow respiratory baseline wander**: per-lead sinusoidal drift at `0.35–0.85 Hz` with amplitude up to `0.10 mV`.
  4. **Additive Gaussian sensor noise**: `SNR >= 15 dB` relative to clean ECG power.
  5. **Precordial vertical electrode placement shift**: `elec_dz_cm in [-2.0, +2.0]` cm applied to `V1..V6`.
  6. **Single-lead severe artifact corruption**: up to 1 of the 8 leads may experience severe high-frequency burst/saturation corruption (clipped to `[-1.5, 1.5]` mV), leaving the remaining 7 leads intact.

---

## 5. Exact Evaluation Metrics & Dual-Lock Grading Criteria

For every case `k` in a hidden evaluation suite (containing MI regimes `M` and healthy control regimes `H`), the grader evaluates predictions against ground truth `(gt_mask, gt_ep, ecg_clean_gt)` and independently re-simulates `(node_labels, ep_params)` through the exact Part A forward engine (at `dt_shift_ms = 0`) to obtain `ecg_resim`:

1. **Scar Core & Border Zone 3D Dice** (`compute_dice_scores`):
   $$\text{Dice}_c = \begin{cases} 1.0 & \text{if } |P_c| + |G_c| = 0, \\ \dfrac{2|P_c \cap G_c|}{|P_c| + |G_c|} & \text{otherwise}, \end{cases} \qquad c \in \{\text{scar } (1),\; \text{bz } (2)\}.$$
2. **Transmural Depth Recovery MAE** (MI cases only):
   $$\text{tm\_mae}_k = \left|\;\overline{\text{tm}}(\text{pred}=1) - \overline{\text{tm}}(\text{gt}=1)\;\right|,$$
   where `\overline{tm}(S)` is the mean of `mesh["tm"]` over node set `S` (`0.0` if `S` is empty).
3. **Patient-Specific Electrophysiology Composite Error**:
   $$\text{ep\_comp\_err}_k = \begin{cases} \dfrac{1}{2}\left(\dfrac{|\widehat{\text{cv}} - \text{cv}|}{0.10} + \dfrac{|\widehat{\text{apd}}_{\max} - \text{apd}_{\max}|}{30.0}\right) & k \in H, \\[8pt] \dfrac{1}{3}\left(\dfrac{|\widehat{\text{cv}} - \text{cv}|}{0.10} + \dfrac{|\widehat{\text{apd}}_{\max} - \text{apd}_{\max}|}{30.0} + \dfrac{|\widehat{\text{bzr}} - \text{bzr}|}{0.25}\right) & k \in M. \end{cases}$$
4. **Chronic vs. Acute MI Phenotype Accuracy** (`phenotype_acc_mi`):
   Fraction of MI cases where `(\widehat{apd_bz_ratio} < 0.95) == (gt_apd_bz_ratio < 0.90)`.
5. **Independent Forward-Model ECG Residual (`fwd_nrmse`) & Self-Consistency (`self_cons`)**:
   $$\text{fwd\_nrmse}_k = \frac{\|\text{ecg\_resim}_k - \text{ecg\_clean\_gt}_k\|_F}{\|\text{ecg\_clean\_gt}_k\|_F + 10^{-12}}, \qquad \text{self\_cons}_k = \frac{\|\text{ecg\_reconstructed}_k - \text{ecg\_resim}_k\|_F}{\|\text{ecg\_resim}_k\|_F + 10^{-12}}.$$
6. **Hard Anatomical & Clinical Safety Invariants**:
   - `rv_fp_count`: number of RV nodes (`tv > 0.5`) labeled `> 0` (`compute_anatomical_penalties`).
   - `bz_viol`: fraction of predicted BZ nodes (`2`) violating LV membership (`tv < 0.5`) or Euclidean distance `<= bz_radius_cm + 0.05` cm to predicted Scar Core (`1`) (`check_bz_halo_consistency`, returning `1.0` if BZ is predicted without Scar Core).
   - `scar_burden_pred`: fraction of all mesh nodes labeled `1`.

### 5.1 Dual-Lock Passing Criteria (ALL MUST PASS -> Reward `1.0`, Else `0.0`)

| Lock Category | Metric | Required Threshold |
|---|---|---|
| **Part A (Forward Exactness)** | `max_lat_mae` / `max_apd_mae` / `max_ecg_diff` | `< 1e-3 ms` / `< 1e-3 ms` / `< 1e-4 mV` |
| **Part A (Forward Speed)** | `steady_ms` (in-process `SimulateECG`) | `< 80.0 ms` |
| **Pooled Axis 1 (Scar 3D Dice)** | `mean_dice_scar_mi` (over MI cases) | `>= 0.750` |
| **Pooled Axis 2 (BZ Halo 3D Dice)** | `mean_dice_bz_mi` (over MI cases) | `>= 0.630` |
| **Pooled Axis 3 (Transmural Depth)** | `mean_tm_mae_mi` (over MI cases) | `<= 0.032` |
| **Pooled Axis 4 (EP Calibration)** | `mean_ep_comp_err` (over all cases) | `<= 0.192` |
| **Pooled Axis 5 (Physics Residual)** | `mean_fwd_nrmse` (over all cases) | `<= 0.112` |
| **Per-Regime Ceiling 1** | `min_dice_scar_mi` (worst MI case) | `>= 0.500` |
| **Per-Regime Ceiling 2** | `max_tm_mae_mi` (worst MI case) | `<= 0.105` |
| **Per-Regime Ceiling 3** | `max_ep_comp_err` (worst case) | `<= 0.580` |
| **Per-Regime Ceiling 4** | `max_fwd_nrmse` (worst case) | `<= 0.340` |
| **Per-Regime Ceiling 5** | `phenotype_acc_mi` (chronic vs. acute) | `>= 0.920` |
| **Hard Safety Lock 1** | `total_rv_fp` (sum over all cases) | `== 0` |
| **Hard Safety Lock 2** | `max_bz_viol` (max over all cases) | `== 0.0` |
| **Hard Safety Lock 3** | `max_healthy_burden` (worst healthy case) | `<= 0.010` |
| **Hard Physics Lock 4** | `max_self_cons` (max over all cases) | `<= 1e-4` |

---

## 6. Runtime, Determinism & Resource Constraints

- **Offline Execution**: Zero external network access during inference or verification.
- **Determinism**: Execution MUST be deterministic across repeated runs on the same input case (fixed seeds, deterministic reductions).
- **Hardware & Memory Budget**: An NVIDIA GPU with PyTorch CUDA is available in the container. Peak combined container RAM + GPU VRAM MUST stay strictly `<= 3.0 GiB` (GPU VRAM `<= 2.0 GiB`).
- **Time Budget**: Verification runs `/workspace/cli.py forward` (Part A) plus `/workspace/cli.py infer-batch` across a 16-case hidden cohort within a `900 s` verifier timeout.
