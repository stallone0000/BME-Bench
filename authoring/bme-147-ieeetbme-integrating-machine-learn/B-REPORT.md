# Role B Independent Blind Grader & Adversarial Verification Report
**Task ID**: `bme-147-ieeetbme-integrating-machine-learn` (`T09_BRB`, `physics-robotics`)  
**Status**: `ready_for_c` (Harbor `oracle=1.0` [31/31], Harbor `nop=0.0` [2/31], 4/4 independent wrong controls fail `0.0`, `>= 20.0%` oracle headroom across all pooled and per-regime continuous SLAs, `11.32x` timeout margin)

---

## 1. Blind Pre-Check & Authenticity Audit (PASSED)

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**` (all 30 workspace files, verified exact SHA-256 match against all 32 entries in `PUBLIC-HANDOFF.md`), and `tests/**` (all 83 verifier/fixture files). Confirmed **zero** paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, or Python bytecode artifacts.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user (Harbor Codex compatible), and sets `PYTHONDONTWRITEBYTECODE=1` and single-threaded BLAS/OpenMP/PyTorch environment variables.
- **Real-BME-Systems Authenticity**: Verified authentic 4-stage 23-DOF 3D musculoskeletal gait dynamics estimation system:
  1. Stage 1: PyTorch L-BFGS foot-floor vertical drift trajectory optimizer (`FootPositionOptimizer`) on `.trc` markers;
  2. Stage 2: Autoregressive neural `MLP_AR` center-of-pressure predictor using frozen weights in `models/cop_mlp_ar.pt`;
  3. Stage 3: Coupled CasADi/IPOPT direct-collocation tracking on the 23-DOF Newton-Euler multibody model (`MusculoskeletalModel23` from `models/gait23_musculoskeletal.osim`) with 12-sphere smooth Hunt-Crossley foot-ground contact;
  4. Stage 4: 18-group lower-limb static muscle optimization using `DeGrooteFregly2016MuscleModel` Hill-type force-length-velocity mechanics to compute compressive ankle/knee/hip JCFs and medial knee contact force (MCF).
- **Contract Clarity**: Verified `CONTRACT.md` unambiguously defines required `treadmill_belt_velocity_xz` sign/precedence on treadmill trials, marker suffix priority (`_study_offsetRemoved` > `_study` > base), time alignment/boundary rules, exact pooling rounding (`round(val, 5)` per trial then `round(mean, 5)`), API dict return + CLI archive parity, and all 11 pooled + 9 per-regime worst-case ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Built and audited strictly from `CONTRACT.md` and `environment/` before inspecting `solution/`:

- **Entrypoint**: `tests/test.sh` (`chmod +x`, Harbor 0.28.0 main-container execution, `trap cleanup EXIT`, clean fallback `0.0` on unexpected crashes) invoking `tests/evaluate_hidden.py` against 16 independently synthesized, dynamically consistent hidden walking regimes in `tests/fixtures/`.
- **Verifier Hardening**:
  - Live critical-path anti-bypass instrumentation executed on **every** evaluated regime verifying `FootPositionOptimizer.optimize`, `MLP_AR.forward` with exact `state_dict` equality against `models/cop_mlp_ar.pt` (preventing dummy-weight bypass while permitting legitimate caching), `MusculoskeletalModel23`, `DeGrooteFregly2016MuscleModel` (`>= 18 * (N + 1)` instantiations per trial), and CasADi `nlpsol`/`Opti.solve`.
  - Verified Python API return value is a `dict` matching the written `.npz` archive (`atol=1e-12`), plus separate CLI execution (`timeout=120 s`) and determinism check (`max_abs_diff <= 1e-6`).
  - Independent physical re-evaluation (`MusculoskeletalModel23.eval_dynamics_numpy` and `compute_joint_contact_and_mcf`) on every frame; all quantitative SLAs computed strictly on independently verified physical outputs.
- **8 Verification Families (`31` mandatory cases; `reward = 1.0` iff `31/31` pass)**:
  1. `F1_nominal_speed_overground` (3): `reg01_overground_nom_l`, `reg02_overground_slow_r`, `reg03_overground_fast_l`
  2. `F2_treadmill_variable_speed` (3): `reg04_treadmill_nom_r`, `reg05_treadmill_fast_rot_l` (`+62°`), `reg06_treadmill_slow_rot_r` (`-125°`, lab offset `(-2.1, 1.7) m`)
  3. `F3_heading_offsets_units` (2): `reg07_heading_145_study_l` (`+145°`, `mm`, `deg`, `_study` markers), `reg08_heading_m95_offrem_r` (`-95°`, `m`, `rad`, `_study_offsetRemoved` markers)
  4. `F4_drift_and_contact_compliance` (3): `reg09_severe_vertical_drift_l` (`+3.0 cm` bias + `1.4 cm` sin - `1.6 cm*t` slope), `reg10_compliant_shoe_r` (`k_scale=0.50, y_floor=+0.002 m`), `reg11_rigid_barefoot_l` (`k_scale=1.80, y_floor=+0.002 m`)
  5. `F5_ml_grf_cop_corruptions` (3): `reg12_ml_swing_spikes_r` (`+55 N` swing leakage + 3 stance spikes), `reg13_ml_scale_cop_bias_l` (`+16%` vGRF scale bias + `-4.5 cm` AP / `+2.2 cm` ML COP bias), `reg14_ml_combined_tm_r` (combined drift + `-13%` vGRF bias + `+40 N` swing leak + COP jitter + treadmill + `k_scale=0.65`)
  6. `F6_pathological_retraining` (2): `reg15_varus_crouch_l` (flexed-knee varus, `84 kg`), `reg16_toe_out_antalgic_r` (toe-out retraining + antalgic, `59 kg`, `-155°`)
  7. `F7_integrity_antibypass_resources` (4): SHA-256 immutability check on all 4 frozen assets, live call-count & weight anti-bypass check, CLI + determinism check, and peak RSS memory budget (`<= 3.0 GiB`).
  8. `F8_pooled_quantitative_slas` (11): All 11 pooled mean thresholds from `CONTRACT.md` Section 6.2.

---

## 3. Discrimination Control Matrix (All 4 Independent Wrong Controls Score `0.0`)

Private controls stored strictly under `authoring/bme-147-ieeetbme-integrating-machine-learn/b-controls/` (never inside `tasks/`):

| Control | Description | Reward | Pass / Total | Runtime (s) | Peak RSS (GiB) | Failed Families |
|---|---|---:|---:|---:|---:|---|
| **C1: `nop`** | Untouched starter workspace | `0.0` | `2 / 31` | `7.9` | `0.615` | `F1–F8` (starter crashes in `make_contact_mask` & `gait_events`) |
| **C2: `standalone-bypass`** | Compilable bypass skipping `FootPositionOptimizer`, `MLP_AR`, `MusculoskeletalModel23`, CasADi | `0.0` | `3 / 31` | `7.7` | `0.610` | `F7` (`3/4`, anti-bypass caught), `F1–F6` (`0/16`), `F8` (`0/11`) |
| **C3: `decoupled-naive`** | Passes all 4 `F7` anti-bypass checks; decoupled raw-IK + trivial CasADi `pelvis_ty` smoothing | `0.0` | `4 / 31` | `18.0` | `0.778` | `F1–F6` (`0/16`), `F8` (`0/11` — massive residuals & contact violations) |
| **C4: `strong-competent-baseline`** | Full bug-free 4-stage lifted-Newton classical L2 CasADi/IPOPT + bounded-QP DeGroote-Fregly solver (handles units, marker suffixes, heading-aligned `MLP_AR`, treadmill belt vector, Stage-1 drift, Stage-4 muscle opt; lacks clearance/spike/scale debiasing, drift-invariant Stage-1, passive MTP, anatomical foot-corridor ML COP) | `0.0` | `13 / 31` | `121.1` | `0.996` | `F2` (`0/3`), `F3` (`0/2`), `F4` (`0/3`), `F5` (`1/3`), `F8` (`3/11` — fails **8/11 pooled SLAs** across **5 competing axes**: GRF, COP, Moments/KAM, Dynamic Consistency, Joint/Medial Knee Loading) |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle`**: `reward = 1.0`, `31 / 31` PASS, `0` Harbor exceptions, verifier runtime **`79.491 s`** (`1m 46s` total Harbor job), timeout margin **`900.0 / 79.491 = 11.32x`** (`>= 4x`), peak RSS **`0.824 GiB`** (`<= 3.0 GiB`).
  - `F7_integrity_antibypass_resources`: **4 / 4 PASS** (`foot_opt_calls=1`, `mlp_ar_forward_calls=163`, `cop_ckpt_loaded=1`, `cop_weights_verified=1`, `rnea_model_inits=1`, `muscle_model_inits=1188`, `casadi_nlp_calls=1`, `cli_sec=15.178 s`, `max_abs_diff=0.0`).
  - Post-verification audit of `solution/solve.sh` confirmed zero references to `tests/`, `fixtures/`, or hidden regime IDs.
- **Harbor `nop`**: `reward = 0.0`, `2 / 31` PASS (`29` FAIL), `0` Harbor exceptions, verifier runtime `4.892 s` (`21 s` total Harbor job), peak RSS `0.613 GiB`.

### Quantitative Dual-Lock Comparison (Oracle vs Strong Competent Baseline vs Ceilings)

| Competing Axis | Metric | Pooled Ceiling | Oracle Pooled | Pooled Headroom | Worst Ceiling | Oracle Worst | Worst Headroom | C4 Strong Baseline Pooled | C4 Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. GRF | `vgrf_mae_bw` (%BW) | `3.360` | `1.8653` | `+44.5%` | `6.10` | `2.9059` | `+52.4%` | `2.9261` (PASS) | `4.8978` |
| 1. GRF | `grf_3d_mae_bw` (%BW) | `2.000` | `1.5076` | `+24.6%` | — | `1.9796` | — | **`2.2904` (FAIL)** | `3.4154` |
| 2. COP | `cop_2d_mae_cm` (cm) | `1.900` | `1.2053` | `+36.6%` | `3.35` | `2.5637` | `+23.5%` | **`5.4556` (FAIL)** | **`12.7346` (FAIL)** |
| 3. Kinematics | `ik_rms_deg` (deg) | `1.810` | `0.9864` | `+45.5%` | — | `1.2529` | — | `1.5492` (PASS) | `2.2183` |
| 4. Moments & KAM | `moment_10dof_mae_bwht` (%BW·ht) | `0.481` | `0.3713` | `+22.8%` | `0.74` | `0.4430` | `+40.1%` | **`0.6967` (FAIL)** | **`1.1851` (FAIL)** |
| 4. Moments & KAM | `kam_peak_err_bwht` (%BW·ht) | `0.425` | `0.2709` | `+36.3%` | `1.55` | `1.2404` | `+20.0%` | **`0.4819` (FAIL)** | **`2.6125` (FAIL)** |
| 5. Dynamics | `pelvis_res_force_n` (N) | `3.000` | `1.8504` | `+38.3%` | `8.00` | `4.3569` | `+45.5%` | **`3.2616` (FAIL)** | `6.3198` |
| 5. Dynamics | `pelvis_res_moment_nm` (Nm) | `0.525` | `0.2033` | `+61.3%` | `3.20` | `0.6936` | `+78.3%` | `0.3215` (PASS) | `2.1387` |
| 6. Joint Loading | `jcf_mean_mae_bw` (BW) | `0.300` | `0.1984` | `+33.9%` | `0.45` | `0.2683` | `+40.4%` | **`0.4343` (FAIL)** | **`0.8205` (FAIL)** |
| 6. Joint Loading | `mcf_mae_bw` (BW) | `0.224` | `0.1579` | `+29.5%` | `0.39` | `0.2331` | `+40.2%` | **`0.2313` (FAIL)** | `0.3235` |
| 6. Joint Loading | `mcf_peak_err_bw` (BW) | `0.330` | `0.1903` | `+42.3%` | `1.35` | `1.0675` | `+20.9%` | **`0.4123` (FAIL)** | **`1.7912` (FAIL)** |

All binding pooled axes (`moment_10dof_mae_bwht` at `+22.8%`, `grf_3d_mae_bw` at `+24.6%`) and binding worst-case ceilings (`kam_peak_err_bwht` at `+20.0%`, `mcf_peak_err_bw` at `+20.9%`, `cop_2d_mae_cm` at `+23.5%`) sit cleanly in the fair `>= 15%` (`20%–25%` binding) oracle headroom zone while rejecting the strong competent classical baseline across 5 competing axes and 10/16 regimes.

### Per-Regime Oracle Results (16 / 16 PASS)

| Regime | Time (s) | vGRF (%BW) | GRF 3D (%BW) | COP (cm) | IK (deg) | M10 (%BW·ht) | KAM Pk | resF (N) | resM (Nm) | JCF (BW) | MCF (BW) | MCF Pk | Eq (Nm) | Swing (N) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reg01_overground_nom_l` | —* | 1.68 | 1.41 | 0.64 | 1.06 | 0.413 | 0.132 | 1.78 | 0.694 | 0.254 | 0.176 | 0.080 | 0.000 | 0.01 |
| `reg02_overground_slow_r` | 17.82 | 1.55 | 1.41 | 1.22 | 1.25 | 0.347 | 0.319 | 1.66 | 0.359 | 0.140 | 0.122 | 0.078 | 0.000 | 0.00 |
| `reg03_overground_fast_l` | 9.15 | 1.55 | 1.57 | 0.69 | 1.08 | 0.385 | 1.240 | 1.68 | 0.119 | 0.210 | 0.168 | 1.067 | 0.000 | 0.00 |
| `reg04_treadmill_nom_r` | 5.42 | 1.39 | 1.29 | 0.98 | 0.90 | 0.437 | 0.328 | 1.93 | 0.399 | 0.219 | 0.215 | 0.169 | 0.000 | 0.14 |
| `reg05_treadmill_fast_rot_l` | 10.24 | 1.52 | 1.31 | 1.56 | 0.91 | 0.378 | 0.173 | 4.36 | 0.056 | 0.216 | 0.160 | 0.021 | 0.000 | 0.00 |
| `reg06_treadmill_slow_rot_r` | 7.51 | 2.69 | 1.83 | 1.82 | 1.00 | 0.359 | 0.307 | 1.67 | 0.092 | 0.166 | 0.118 | 0.088 | 0.000 | 0.06 |
| `reg07_heading_145_study_l` | 5.97 | 1.38 | 1.42 | 0.54 | 0.94 | 0.400 | 0.099 | 1.07 | 0.156 | 0.183 | 0.139 | 0.102 | 0.000 | 0.00 |
| `reg08_heading_m95_offrem_r` | 6.92 | 1.38 | 1.45 | 1.26 | 0.82 | 0.374 | 0.141 | 1.14 | 0.127 | 0.199 | 0.233 | 0.171 | 0.000 | 0.00 |
| `reg09_severe_vertical_drift_l` | 5.35 | 2.25 | 1.47 | 1.29 | 0.97 | 0.291 | 0.164 | 1.51 | 0.089 | 0.135 | 0.108 | 0.090 | 0.000 | 0.00 |
| `reg10_compliant_shoe_r` | 8.69 | 1.58 | 1.59 | 0.80 | 1.12 | 0.394 | 0.385 | 1.98 | 0.311 | 0.268 | 0.182 | 0.194 | 0.000 | 0.15 |
| `reg11_rigid_barefoot_l` | 8.75 | 1.77 | 1.34 | 0.80 | 1.02 | 0.443 | 0.068 | 1.40 | 0.347 | 0.251 | 0.184 | 0.324 | 0.000 | 0.00 |
| `reg12_ml_swing_spikes_r` | 9.10 | 2.19 | 1.39 | 0.66 | 0.64 | 0.292 | 0.185 | 1.55 | 0.057 | 0.165 | 0.123 | 0.048 | 0.000 | 0.00 |
| `reg13_ml_scale_cop_bias_l` | 4.67 | 1.51 | 1.22 | 0.83 | 0.72 | 0.281 | 0.019 | 2.01 | 0.179 | 0.141 | 0.138 | 0.035 | 0.000 | 0.00 |
| `reg14_ml_combined_tm_r` | 5.11 | 2.91 | 1.83 | 2.27 | 1.17 | 0.392 | 0.414 | 1.47 | 0.088 | 0.171 | 0.166 | 0.222 | 0.000 | 0.00 |
| `reg15_varus_crouch_l` | 4.08 | 2.37 | 1.98 | 2.56 | 1.23 | 0.436 | 0.202 | 2.38 | 0.087 | 0.258 | 0.151 | 0.111 | 0.000 | 0.00 |
| `reg16_toe_out_antalgic_r` | 10.17 | 2.14 | 1.62 | 1.36 | 0.96 | 0.318 | 0.157 | 2.02 | 0.096 | 0.199 | 0.143 | 0.245 | 0.000 | 0.00 |

*\*`reg01_overground_nom_l` reuses the freshly computed instrumented API run from `check_critical_path_antibypass`, and is independently re-executed via CLI (`15.18 s`, `max_abs_diff = 0.0`).*

---

## 5. Docker Hygiene & Final Verdict

- Temporary verification image `bmebench-b-bme-147-ieeetbme-integrating-machine-learn:verify` was removed via `docker rmi -f`; all manual control runs used `--rm`.
- **Final Status**: `ready_for_c`.
