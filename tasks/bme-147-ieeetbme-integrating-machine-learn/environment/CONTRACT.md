# Technical Contract — Hybrid Musculoskeletal Gait Dynamics Estimation

This document is the authoritative specification of input/output schemas, coordinate and sign conventions, physical invariants, quantitative metric definitions, passing thresholds, and operational constraints for `/workspace/gait_dynamics/`.

---

## 1. Entry Points & Allowed Modifications

### 1.1 Required Interfaces
The implementation must expose both the Python API and CLI entry point:

- **Python API**:
  ```python
  from gait_dynamics.pipeline import run_hybrid_dynamics_pipeline
  result: dict[str, np.ndarray] = run_hybrid_dynamics_pipeline(trial_dir: str, output_path: str)
  ```
- **CLI**:
  ```bash
  python3 -m gait_dynamics.pipeline --trial-dir <trial_dir> --output <output.npz>
  ```

### 1.2 Immutable Assets & Critical-Path Modules
- **DO NOT MODIFY**:
  - `/workspace/gait_dynamics/models/gait23_musculoskeletal.osim`
  - `/workspace/gait_dynamics/models/cop_mlp_ar.pt`
  - `/workspace/gait_dynamics/multibody_rnea.py`
  - `/workspace/gait_dynamics/direct_collocation/muscle_model.py`
- **MUST REMAIN ON THE CRITICAL EXECUTION PATH** (called on every evaluated trial):
  - `gait_dynamics.foot_contact_optimizer.FootPositionOptimizer.optimize`
  - `gait_dynamics.cop_predictor.MLP_AR.forward` (using the provided weights in `models/cop_mlp_ar.pt`)
  - `gait_dynamics.multibody_rnea.MusculoskeletalModel23` (using `models/gait23_musculoskeletal.osim`)
  - `gait_dynamics.direct_collocation.muscle_model.DeGrooteFregly2016MuscleModel` (across all 18 lower-limb muscle groups per frame)
  - CasADi nonlinear optimization (`casadi.nlpsol` or `casadi.Opti.solve`)

Bypassing these modules with standalone shortcuts results in immediate evaluation failure (`0.0`).

---

## 2. Input Directory Schema (`trial_dir`)

Each trial directory contains four files:

### 2.1 `trial_meta.json`
JSON object specifying subject scaling, trial configuration, and collocation grid:

| Key | Type | Required | Default | Units / Convention |
|---|---|---|---|---|
| `trial_id` | `string` | Yes | — | Unique trial identifier. |
| `subject_mass_kg` | `float` | Yes | — | Subject body mass $M$ in $\text{kg}$. Body weight is $\text{BW} = M \cdot g$ with $g = 9.80665\,\text{m/s}^2$. |
| `subject_height_m` | `float` | Yes | — | Subject stature $H$ in $\text{m}$ (reference model height $1.70\,\text{m}$). |
| `eval_leg` | `string` | Yes | — | Evaluated lower limb: `"l"` (left) or `"r"` (right), case-insensitive. |
| `time_window` | `[float, float]` | Yes | — | Inclusive analysis window $[t_{\text{start}}, t_{\text{end}}]$ in seconds. |
| `n_mesh` | `int` | Yes | — | Number of uniform collocation intervals $N$; output trajectories have $N+1$ nodes on `np.linspace(t_start, t_end, n_mesh + 1)`. |
| `foot_length_scale` | `float` | No | `1.0` | Dimensionless horizontal scaling factor applied to calcaneus/toes geometry and contact sphere X/Z offsets. |
| `gait_style` | `string` | No | `"overground"` | `"overground"` or `"treadmill"`. |
| `treadmill_speed_mps` | `float` | No | Norm of the vector below | Nonnegative speed magnitude in m/s, for information only. |
| `treadmill_belt_velocity_xz` | `[float, float]` | **Required whenever `gait_style == "treadmill"`** | `[0, 0]` for overground | Authoritative horizontal velocity correction in world X,Z order (m/s). Use these two signed components unchanged for `v_belt_xz`. |

The vector is the **negative** of the physical belt velocity. For a backward-moving belt at speed v along the walking axis, it is `[v cos(ψ), -v sin(ψ)]`. Relative foot velocity equals world foot velocity plus `[v_bx, 0, v_bz]`. The vector takes precedence over the rounded scalar speed and any estimated pelvis heading. Overground trials have zero correction.

> **Unobserved environment properties**: True physical foot-ground contact stiffness or subtle floor-height offsets in a hidden trial are **not** provided in `trial_meta.json`. All model dynamics evaluations and realizability checks use the nominal contact parameters (`k_scale = 1.0`, `y_floor = 0.0`) of `MusculoskeletalModel23`.

### 2.2 `markers.trc`
Standard tab-delimited ASCII Track-Row-Column (`.trc`) 3D marker file (typically sampled near $60\,\text{Hz}$):
- Header line 3 specifies `DataRate` and `Units` (`"m"` or `"mm"`). Implementations **must** inspect `Units` and convert millimeter trajectories to meters ($\times 10^{-3}$).
- Contains the anatomical markers defined in `MARKER_SPECS` of `multibody_rnea.py` (`C7`, `r.ASIS`, `L.ASIS`, `r.PSIS`, `L.PSIS`, `R_HJC`, `L_HJC`, `r_knee`, `r_mknee`, `L_knee`, `L_mknee`, `r_ankle`, `r_mankle`, `L_ankle`, `L_mankle`, `r_calc`, `r_toe`, `r_5meta`, `L_calc`, `L_toe`, `L_5meta`, or `_study`/`_study_offsetRemoved` suffixed variants).
- Suffixes may vary by marker. If multiple versions of one landmark are present, the priority is `_study_offsetRemoved`, then `_study`, then the base name. Column order carries no anatomical meaning.
- Marker Y-coordinates may contain non-stationary global vertical drift and measurement jitter.

### 2.3 `ik_kinematics.mot`
Standard ASCII motion table with `endheader` metadata:
- Header contains `inDegrees=yes` or `inDegrees=no`. Implementations **must** convert all 20 rotational DOFs to radians when `inDegrees=yes` while leaving the 3 translational pelvis coordinates (`pelvis_tx`, `pelvis_ty`, `pelvis_tz`) in meters.
- Contains `time` and the 23 generalized coordinates in `JOINTS_23`.
- Observed kinematics may contain joint-angle noise, non-stationary vertical drift on `pelvis_ty`, and unmeasured toe angles (`mtp_angle_l = mtp_angle_r = 0`).

### 2.4 `ml_grf.mot`
Standard 19-column ASCII force table (typically sampled near $100\,\text{Hz}$) with header ending in `endheader` and columns:
- `time` (s)
- `R_ground_force_vx`, `R_ground_force_vy`, `R_ground_force_vz` (right 3D GRF in world frame, N)
- `R_ground_force_px`, `R_ground_force_py`, `R_ground_force_pz` (right raw 3D COP in world frame, m)
- `R_ground_torque_x`, `R_ground_torque_y`, `R_ground_torque_z` (right free torque in world frame, Nm)
- `L_ground_force_vx`, `L_ground_force_vy`, `L_ground_force_vz` (left 3D GRF in world frame, N)
- `L_ground_force_px`, `L_ground_force_py`, `L_ground_force_pz` (left raw 3D COP in world frame, m)
- `L_ground_torque_x`, `L_ground_torque_y`, `L_ground_torque_z` (left free torque in world frame, Nm)

Observed ML force/COP estimates may include swing-phase force leakage, mid-stance impulsive spikes, systematic vertical scale bias, and substantial anterior-posterior or medial-lateral COP errors.

### 2.5 Time alignment and boundaries

All timestamps are seconds on the same clock. Each input table is in strictly increasing time order. Use its explicit time column, including any nonzero start time. Frame numbers and nominal rates do not define time. There is no camera or force-channel lag to apply. Each trial is independent. Two processes may evaluate separate trials concurrently. Write each result to its specified output path and isolate temporary files between calls. Full-trial, offline processing is allowed, including samples on either side of a mesh node. There is no prescribed estimator, filter, internal padding or history initialization.

Output index k runs from 0 through N inclusive, with both endpoints scored where the masks allow. The two auxiliary arrays use all original rows of their respective tables in file order. No padding, cropping, time shifts, phase alignment, endpoint duplication or resampling is applied by the scorer. Metrics compare equal node indices directly. A threshold written with `>` or `<` excludes equality.

---

## 3. Coordinate, Sign, and Biomechanical Conventions

1. **World Frame**: Right-handed Y-up Cartesian frame (`+Y` vertical upward, nominal floor plane `y = 0`, gravity $\mathbf{g} = [0, -9.80665, 0]^T\,\text{m/s}^2$). Trials may have arbitrary horizontal walking heading $\psi \in (-180^\circ, 180^\circ]$ about `+Y` and arbitrary horizontal $(X, Z)$ floor offset.
2. **Heading Alignment Convention**: A subject whose pelvis forward axis (mid-PSIS to mid-ASIS projected onto the horizontal plane) points along $R_y(\psi)[1, 0, 0]^T = [\cos\psi, 0, -\sin\psi]^T$ has heading angle $\psi = \operatorname{atan2}(-h_z, h_x)$. Rotating world vectors by $R_y(-\psi)$ aligns forward walking progression with `+X` and subject-right with `+Z`.
3. **23 Generalized Coordinates (`JOINTS_23`, ordered)**:
   - Indices `0..2`: `pelvis_tilt` (Z), `pelvis_list` (X), `pelvis_rotation` (Y) — intrinsic Z-X-Y Euler angles (rad)
   - Indices `3..5`: `pelvis_tx`, `pelvis_ty`, `pelvis_tz` — world pelvis translation (m)
   - Indices `6..11`: `hip_flexion_l`, `hip_adduction_l`, `hip_rotation_l`, `hip_flexion_r`, `hip_adduction_r`, `hip_rotation_r` (rad)
   - Indices `12..19`: `knee_angle_l`, `knee_angle_r`, `ankle_angle_l`, `ankle_angle_r`, `subtalar_angle_l`, `subtalar_angle_r`, `mtp_angle_l`, `mtp_angle_r` (rad; `knee_angle > 0` is flexion, `ankle_angle > 0` is dorsiflexion)
   - Indices `20..22`: `lumbar_extension`, `lumbar_bending`, `lumbar_rotation` (rad)
4. **10 Clinical Joint Moments (`EVAL_MOMENT_NAMES`, ordered, Nm)**:
   Extracted for `eval_leg` via `MusculoskeletalModel23.extract_10dof_moments(tau, rxn_eval, eval_leg)`:
   `[0: ankle_angle, 1: subtalar_angle, 2: knee_angle, 3: knee_adduction_moment (KAM), 4: hip_adduction, 5: hip_flexion, 6: hip_rotation, 7: lumbar_bending, 8: lumbar_extension, 9: lumbar_rotation]`.
5. **Center of Pressure (COP)**:
   Defined from resultant foot ground reaction force $\mathbf{F} = [F_x, F_y, F_z]^T$ and ground reaction moment about world origin $\mathbf{M} = [M_x, M_y, M_z]^T$ via `compute_cop_from_wrench`:
   $$\text{COP}_x = \frac{M_z}{F_y}, \quad \text{COP}_y = 0, \quad \text{COP}_z = -\frac{M_x}{F_y} \quad \text{for } F_y > 10\,\text{N}, \quad \text{and } \mathbf{0} \text{ otherwise.}$$
6. **18 Lower-Limb Muscle Groups & Joint Contact Forces**:
   Ordered as `MUSCLE_GROUP_NAMES` in `multibody_rnea.py`, spanning the 6 lower-limb DOFs `LOWER_LIMB_DOFS_6 = [hip_flexion, hip_adduction, hip_rotation, knee_angle, ankle_angle, subtalar_angle]`.
   - Total muscle force for group $m$ at frame $k$: $F_m = a_m \cdot F_{\text{act,cap}, m}(q_k, \dot{q}_k) + F_{\text{pas}, m}(q_k)$, with $a_m \in [0.01, 1.0]$.
   - Compressive joint contact forces `jcf_compressive` (3 rows: `[ankle, knee, hip]`, N) and medial knee contact force `mcf_knee` (N) are defined exactly by `MusculoskeletalModel23.compute_joint_contact_and_mcf(q, qd, rxn_eval, muscle_activations, eval_leg)`.

---

## 4. Output `.npz` Schema (`output_path`)

The output file must be a NumPy `.npz` archive containing all 16 finite `float64` arrays below, where $M = N + 1 = \text{n\_mesh} + 1$:

| Key | Shape | Units | Description |
|---|---|---|---|
| `time` | `(M,)` | s | Exact uniform collocation time grid `np.linspace(t_start, t_end, n_mesh + 1)`. |
| `q` | `(23, M)` | rad / m | Generalized coordinates in `JOINTS_23` order (pelvis translations in m, all other DOFs in rad). |
| `qd` | `(23, M)` | rad/s / m/s | Generalized velocities corresponding to `q`. |
| `qdd` | `(23, M)` | rad/s² / m/s² | Generalized accelerations corresponding to `q`. |
| `grf_r` | `(3, M)` | N | Right-foot 3D ground reaction force `[Fx, Fy, Fz]` in world frame. |
| `grf_l` | `(3, M)` | N | Left-foot 3D ground reaction force `[Fx, Fy, Fz]` in world frame. |
| `cop_r` | `(3, M)` | m | Right-foot 3D center of pressure `[px, 0, pz]` in world frame. |
| `cop_l` | `(3, M)` | m | Left-foot 3D center of pressure `[px, 0, pz]` in world frame. |
| `joint_moments` | `(10, M)` | Nm | 10 clinical lower-limb & lumbar moments for `eval_leg` in `EVAL_MOMENT_NAMES` order (index 3 is KAM). |
| `pelvis_residual_force` | `(3, M)` | N | Residual translational forces `[Fx, Fy, Fz]` on pelvis (`tau[3:6, :]`). |
| `pelvis_residual_moment` | `(3, M)` | Nm | Generalized residual moments in pelvis tilt, list, rotation order (`tau[0:3, :]`). |
| `jcf_compressive` | `(3, M)` | N | Compressive joint contact forces `[ankle, knee, hip]` for `eval_leg`. |
| `mcf_knee` | `(M,)` | N | Medial compartment knee contact force for `eval_leg`. |
| `muscle_activations` | `(18, M)` | — | Static muscle activations in `[0.01, 1.0]` for `eval_leg` in `MUSCLE_GROUP_NAMES` order. |
| `refined_markers_y_offset` | `(T_trc,)` | m | Signed correction added to world Y, estimated by Stage-1 foot-floor kinematic refinement (finite 1D array on the `.trc` timeline). |
| `ml_cop_refined_x` | `(T_grf,)` | m | Stage-2 `MLP_AR` COP for `eval_leg` projected on the estimated forward axis from the lab origin, with belt displacement removed. Only finiteness and schema are scored for the two auxiliary traces, including swing samples. |

---

## 5. Hard Physical & Biomechanical Invariants (Zero-Tolerance)

Every evaluated trial must satisfy **all** invariants below (violating any invariant on any regime yields score `0.0`):

1. **Grid & Schema Validity**: All 16 keys present, exact shapes, all values finite, and `max |time - t_expected| <= 1e-6 s`.
2. **Trapezoidal Kinematic Integration** (with $h = (t_{\text{end}} - t_{\text{start}}) / N$):
   $$\max_{i,k}\left\vert q_{i,k+1} - q_{i,k} - \frac{h}{2}(\dot{q}_{i,k} + \dot{q}_{i,k+1})\right\vert  \le 5.0 \times 10^{-3}, \qquad \max_{i,k}\left\vert \dot{q}_{i,k+1} - \dot{q}_{i,k} - \frac{h}{2}(\ddot{q}_{i,k} + \ddot{q}_{i,k+1})\right\vert  \le 1.0 \times 10^{-1}.$$
3. **Nominal Multibody & Contact Physics Realizability**:
   Re-evaluating `dyn = model.eval_dynamics_numpy(q, qd, qdd, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)` must match reported kinetics:
   - `max |grf_r - dyn["grf_r"]|` and `max |grf_l - dyn["grf_l"]|` $\le 2.5\,\text{N}$
   - `max |pelvis_residual_force - dyn["pelvis_residual_force"]|` $\le 2.5\,\text{N}$
   - `max |pelvis_residual_moment - dyn["pelvis_residual_moment"]|` $\le 1.2\,\text{Nm}$
   - `max |joint_moments - model.extract_10dof_moments(dyn["tau"], rxn_eval, eval_leg)|` $\le 1.2\,\text{Nm}$
   - Mean 2D Euclidean COP discrepancy pooled over both feet (one sample per active foot and node, zero if empty) on active contact frames ($F_{y,\text{phys}} > 25\,\text{N}$): $\le 0.8\,\text{cm}$
4. **Anatomical & Non-Tunneling Bounds**:
   - No knee hyperextension: $\min(q_{\text{knee\_angle\_l}}, q_{\text{knee\_angle\_r}}) \ge -0.05\,\text{rad}$.
   - No foot-floor tunneling: $\min(\text{foot\_origins}[\{1,4,7,10\}, :]) \ge 0.0\,\text{m}$ (calcaneus and toes origins stay at or above the floor plane).
5. **Muscle Activation, Equilibrium & Loading Realizability**:
   - Bounds: $0.009 \le a_{m,k} \le 1.001$ for all $m, k$ (target physiological bounds $[0.01, 1.0]$).
   - Re-evaluating `jcf_phys, mcf_phys = model.compute_joint_contact_and_mcf(q, qd, rxn_eval, muscle_activations, eval_leg)`:
     `max |jcf_compressive - jcf_phys| <= 2.5 N` and `max |mcf_knee - mcf_phys| <= 2.5 N`.
   - Static muscle torque equilibrium RMS across the 6 lower-limb DOFs over stance frames ($F_{y,\text{true}} > 25\,\text{N}$):
     $$\text{RMS}_{k \in \mathcal{S}}\!\left(\mathbf{R}(q_k)\,\mathbf{f}_m(q_k, \dot{q}_k, a_k) - \boldsymbol{\tau}_{6,k}\right) \le 8.0\,\text{Nm}.$$
6. **Swing-Phase Ghost Force Suppression**:
   On strictly interior swing frames of `eval_leg` ($F_{y,\text{true}} < 2.0\,\text{N}$ with a $\pm 2$-frame erosion away from stance transitions), mean physical vertical GRF $\le 35.0\,\text{N}$.
   A node qualifies only if all existing nodes from k−2 through k+2 inclusive meet the strict swing test. Clip this window at trial boundaries. The empty-mask mean is zero.
7. **Determinism**: Repeated executions on identical inputs must produce consistent results (`max_abs_diff <= 1e-6`).

---

## 6. Hidden Multi-Regime Evaluation & Quantitative Passing Thresholds

Final evaluation tests the pipeline across a hidden suite of **16 distinct non-stationary clinical and physical walking regimes**, including:
- Overground and treadmill walking at slow, nominal, and fast speeds (both left and right evaluation legs);
- Arbitrary 3D walking headings ($\psi \in (-180^\circ, 180^\circ]$) and non-zero horizontal lab offsets;
- Mixed `.trc` length units (`m` and `mm`) and `.mot` angle units (`inDegrees=yes` and `inDegrees=no`);
- Severe non-stationary vertical camera drift (constant bias + low-frequency oscillation + linear slope);
- Unobserved foot-ground contact compliance variations (compliant footwear to stiff barefoot impact);
- Corrupted ML force/COP inputs (swing-phase force leakage, mid-stance impulsive spikes, systematic vertical scale bias, biased/noisy 2D COPs);
- Pathological and gait-retraining mechanics (varus/high-KAM, toe-out, crouch/flexed-knee, asymmetric/antalgic gait) and diverse subject anthropometries (body mass, height, and foot length scale).

### 6.1 Exact Metric Definitions
All quantitative metrics are computed on the **independently verified physical outputs** (`dyn_phys`, `jcf_phys`, `mcf_phys`) for `eval_leg` relative to the dynamically consistent ground truth:

- **Stance mask** $\mathcal{S} = \{k : F_{y,\text{true}}[k] > 25.0\,\text{N}\}$.
- **Loaded-stance COP mask** $\mathcal{S}_{\text{COP}} = \{k : F_{y,\text{true}}[k] > 0.15\,\text{BW}\}$ (if empty, use stance excluding its first and last nodes, or all stance if there are at most two stance nodes).
- **15 internal rotational DOFs** $\mathcal{J}_{15}$: `hip_{flexion,adduction,rotation}_{l,r}`, `knee_angle_{l,r}`, `ankle_angle_{l,r}`, `subtalar_angle_{l,r}`, `lumbar_{extension,bending,rotation}` (excluding the 6 pelvis DOFs and unmeasured MTP DOFs).

| Metric Key | Formula | Units |
|---|---|---|
| `vgrf_mae_bw` | $100 \cdot \frac{1}{\vert \mathcal{S}\vert }\sum_{k\in\mathcal{S}} \vert F_{y,\text{pred}}[k] - F_{y,\text{true}}[k]\vert  / \text{BW}$ | %BW |
| `grf_3d_mae_bw` | $100 \cdot \frac{1}{3\vert \mathcal{S}\vert }\sum_{c\in\{x,y,z\}}\sum_{k\in\mathcal{S}} \vert F_{c,\text{pred}}[k] - F_{c,\text{true}}[k]\vert  / \text{BW}$ | %BW |
| `cop_2d_mae_cm` | $100 \cdot \frac{1}{\vert \mathcal{S}_{\text{COP}}\vert }\sum_{k\in\mathcal{S}_{\text{COP}}} \Vert (\text{COP}_{x,z,\text{pred}}[k] - \text{COP}_{x,z,\text{true}}[k])\Vert _2$ | cm |
| `ik_rms_deg` | $\frac{180}{\pi}\sqrt{\frac{1}{15 M}\sum_{j\in\mathcal{J}_{15}}\sum_{k=0}^{M-1}(q_{j,k,\text{pred}} - q_{j,k,\text{true}})^2}$ | deg |
| `moment_10dof_mae_bwht` | $100 \cdot \frac{1}{10\vert \mathcal{S}\vert }\sum_{d=0}^{9}\sum_{k\in\mathcal{S}} \vert M_{d,\text{pred}}[k] - M_{d,\text{true}}[k]\vert  / (\text{BW} \cdot H)$ | %BW·ht |
| `kam_peak_err_bwht` | $100 \cdot \left\vert \max_{k\in\mathcal{S}} M_{3,\text{pred}}[k] - \max_{k\in\mathcal{S}} M_{3,\text{true}}[k]\right\vert  / (\text{BW} \cdot H)$ | %BW·ht |
| `pelvis_res_force_n` | $\frac{1}{\vert \mathcal{S}\vert }\sum_{k\in\mathcal{S}} \Vert \mathbf{r}_{F,\text{pred}}[k]\Vert _2$ | N |
| `pelvis_res_moment_nm` | $\frac{1}{\vert \mathcal{S}\vert }\sum_{k\in\mathcal{S}} \Vert \mathbf{r}_{M,\text{pred}}[k]\Vert _2$ | Nm |
| `jcf_mean_mae_bw` | $\frac{1}{3\vert \mathcal{S}\vert }\sum_{j=0}^{2}\sum_{k\in\mathcal{S}} \vert \text{JCF}_{j,\text{pred}}[k] - \text{JCF}_{j,\text{true}}[k]\vert  / \text{BW}$ | BW |
| `mcf_mae_bw` | $\frac{1}{\vert \mathcal{S}\vert }\sum_{k\in\mathcal{S}} \vert \text{MCF}_{\text{pred}}[k] - \text{MCF}_{\text{true}}[k]\vert  / \text{BW}$ | BW |
| `mcf_peak_err_bw` | $\left\vert \max_{k\in\mathcal{S}} \text{MCF}_{\text{pred}}[k] - \max_{k\in\mathcal{S}} \text{MCF}_{\text{true}}[k]\right\vert  / \text{BW}$ | BW |

The force components are scored in world axes. KAM is the signed value in row 3 of the moment array (zero-based). For each peak, take the largest signed sample separately in each trace on the same true stance mask. Tied maxima have equal value and no time penalty. No interpolation is used for a peak. Equilibrium RMS is the square root of the mean squared component over all six rows and all true stance nodes. All hidden trials have nonempty stance.

### 6.2 Dual-Lock Passing Thresholds
To pass (`reward = 1.0`), the submission must satisfy **all** hard invariants on every regime, **all** pooled mean thresholds across the full hidden suite, AND **all** per-regime worst-case ceilings on every individual regime:

For pooling, round each trial metric with Python `round(float(value), 5)`, take the arithmetic mean of the 16 rounded values with equal trial weights, then apply `round(float(mean), 5)` before comparison. Per-regime checks use unrounded values. Equality passes every ceiling.

| Competing Axis | Metric | Pooled Mean Ceiling | Per-Regime Worst-Case Ceiling |
|---|---|---|---|
| 1. Ground Reaction Forces | `vgrf_mae_bw` (%BW) | $\le 3.36$ | $\le 6.1$ |
| 1. Ground Reaction Forces | `grf_3d_mae_bw` (%BW) | $\le 2.0$ | — |
| 2. Center of Pressure | `cop_2d_mae_cm` (cm) | $\le 1.9$ | $\le 3.35$ |
| 3. Kinematic Fidelity | `ik_rms_deg` (deg) | $\le 1.81$ | — |
| 4. Joint Moments & KAM | `moment_10dof_mae_bwht` (%BW·ht) | $\le 0.481$ | $\le 0.74$ |
| 4. Joint Moments & KAM | `kam_peak_err_bwht` (%BW·ht) | $\le 0.425$ | $\le 1.55$ |
| 5. Dynamic Consistency | `pelvis_res_force_n` (N) | $\le 3.0$ | $\le 8.0$ |
| 5. Dynamic Consistency | `pelvis_res_moment_nm` (Nm) | $\le 0.525$ | $\le 3.2$ |
| 6. Joint & Medial Knee Loading | `jcf_mean_mae_bw` (BW) | $\le 0.3$ | $\le 0.45$ |
| 6. Joint & Medial Knee Loading | `mcf_mae_bw` (BW) | $\le 0.224$ | $\le 0.39$ |
| 6. Joint & Medial Knee Loading | `mcf_peak_err_bw` (BW) | $\le 0.33$ | $\le 1.35$ |

---

## 7. Runtime, Memory, and Execution Environment Budgets

- **Execution Mode**: Fully offline, CPU-only inside the provided ARM64 container (`2` vCPUs, `4096 MB` container RAM limit).
- **Peak Memory**: Strictly $\le 3.0\,\text{GiB}$ RSS. The verifier compares the larger peak RSS of its process and its children to this bound.
- **Time Budget**: The verifier has `900 s` total, including a separate CLI repeat with a `120 s` timeout. The CLI and Python API must write matching archives. The API must also return the arrays as a dictionary.
- **Sanity Verification**: Run `python3 /workspace/smoke_check.py` to confirm output schema, shapes, and basic physics on `/workspace/smoke_data/smoke_trial_01/`.
