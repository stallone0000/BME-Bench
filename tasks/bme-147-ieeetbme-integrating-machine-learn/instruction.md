# Hybrid Musculoskeletal Gait Dynamics Estimation

## Objective

Complete and repair the 4-stage video-based hybrid musculoskeletal gait dynamics estimation package in `/workspace/gait_dynamics/` so that `gait_dynamics.pipeline.run_hybrid_dynamics_pipeline(trial_dir, output_path)` accurately estimates dynamically consistent 3D walking kinematics, ground reaction forces (GRFs), centers of pressure (COPs), 10 lower-limb and lumbar joint moments (including the knee adduction moment), compressive ankle/knee/hip joint contact forces (JCFs), and medial knee contact force (MCF) across diverse clinical and physical walking regimes.

## Workspace Layout

- `/workspace/CONTRACT.md` — Authoritative specification of input/output file formats, coordinate and sign conventions, physical invariants, exact metric definitions, and passing thresholds.
- `/workspace/gait_dynamics/` — Core musculoskeletal dynamics package:
  - `multibody_rnea.py` — 23-DOF 3D multibody inverse dynamics, 12-sphere smooth Hunt-Crossley foot-ground contact model, 3D joint reactions, and 18-group lower-limb muscle geometry parsed from `models/gait23_musculoskeletal.osim`.
  - `trc_io.py`, `mot_io.py` — Marker (`.trc`) and motion/force (`.mot`) I/O utilities.
  - `gait_events.py` — Gait event segmentation and stance-phase mapping.
  - `foot_contact_optimizer.py` — Foot-floor vertical kinematic trajectory optimizer (`FootPositionOptimizer`).
  - `cop_predictor.py` — Autoregressive neural center-of-pressure predictor (`MLP_AR`) loaded from `models/cop_mlp_ar.pt`.
  - `direct_collocation/` — Optimal control utilities, passive torque / actuator dynamics helpers, bounds, initial guesses, settings, and `hybrid_tracker.py`.
  - `joint_loading.py` — Lower-limb static muscle optimization and joint contact / medial knee loading estimator.
  - `pipeline.py` — End-to-end CLI and Python entry point (`run_hybrid_dynamics_pipeline`).
- `/workspace/smoke_data/smoke_trial_01/` — Minimal single-trial public sanity fixture.
- `/workspace/smoke_check.py` — Public sanity verifier checking output schema and basic physical realizability on the smoke fixture.

## Requirements

1. Read `/workspace/CONTRACT.md` in full before making modifications.
2. Repair and complete the coupled pipeline inside `/workspace/gait_dynamics/`, keeping the existing model assets (`models/gait23_musculoskeletal.osim`, `models/cop_mlp_ar.pt`) and core package interfaces (`FootPositionOptimizer`, `MLP_AR`, `MusculoskeletalModel23`, `DeGrooteFregly2016MuscleModel`, `direct_collocation`, `run_hybrid_dynamics_pipeline`) intact on the execution path.
3. Do not modify `models/gait23_musculoskeletal.osim`, `models/cop_mlp_ar.pt`, or the physical definitions inside `multibody_rnea.py` and `direct_collocation/muscle_model.py`.
4. Ensure execution is fully offline, deterministic, and within the container CPU/memory/time limits.
5. Verify your implementation with `python3 /workspace/smoke_check.py` (passing the public smoke check verifies schema and basic physics only; final evaluation runs a hidden multi-regime stress suite).
