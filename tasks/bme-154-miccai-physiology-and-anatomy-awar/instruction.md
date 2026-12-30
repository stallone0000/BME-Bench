# Cardiac Digital Twin Forward Calibration & Inverse Myocardial Infarction Inference

You are working inside `/workspace/`, which contains a 3D biventricular cardiac electrophysiology forward simulator and an inverse myocardial infarction (MI) inference package (`cardiac_dt/`), a CLI entrypoint (`/workspace/cli.py`), and a minimal sanity checker (`/workspace/check_smoke.py`).

Read `/workspace/CONTRACT.md` in full before editing. You have two tightly coupled engineering deliverables:

1. **Part A — Repair and Accelerate the Forward Cardiac Digital Twin Engine**:
   - Fix the physical modeling defects and unvectorized bottlenecks in:
     - `/workspace/cardiac_dt/simulation/propagation_models.py` (`EikonalDjikstraTet_withScar`)
     - `/workspace/cardiac_dt/simulation/electrophysiology_functions.py` (`ElectrophysiologyAPDmap`)
     - `/workspace/cardiac_dt/simulation/ecg_functions.py` (`PseudoEcgTetFromVM`)
   - Ensure `/workspace/cli.py forward` and in-process `SimulateECG.simulate_particle` match every forward physics equation, unit convention, and latency target specified in `/workspace/CONTRACT.md` Section 3.

2. **Part B — Implement Coupled Physiology- and Anatomy-Aware Inverse MI Inference**:
   - Implement `infer_patient_mi(mesh_dict, ecg_observed, meta_dict)` in `/workspace/cardiac_dt/inference/inverse_engine.py` (invoked by `/workspace/cli.py infer` and `/workspace/cli.py infer-batch`).
   - From a patient's 3D biventricular tetrahedral mesh and observed 8-lead QRS–T ECG (`[I, II, V1..V6]`), jointly infer:
     - 3D node-wise tissue labels (`0 = healthy`, `1 = dense scar core`, `2 = border zone`),
     - patient-specific baseline and remodeled electrophysiology parameters (`cv_scale`, `apd_max`, `apd_min`, `g_tm`, `apd_bz_ratio`, `dt_shift_ms`, `elec_dz_cm`, `global_gain`),
     - forward-consistent reconstructed clean ECG (`ecg_reconstructed`), and
     - per-lead reliability weights (`suspect_lead_weights`).
   - Your solver must generalize deterministically across all clinical, anatomical, pathological (healthy controls, transmural/subendocardial single-territory MI, bifocal MI, chronic vs. acute border-zone remodeling), and acquisition confounder regimes (QRS timing shifts, baseline wander, sensor noise, precordial vertical electrode shifts, and single-lead burst/saturation artifacts) specified in `/workspace/CONTRACT.md` Section 4, satisfying all Dual-Lock accuracy, per-regime worst-case, forward self-consistency, anatomical safety, memory (`<= 3.0 GiB` total RAM+VRAM), and runtime requirements in Sections 5–6.

## Verification

Run the minimal public sanity check to validate interfaces, schema, and basic forward/inverse functionality:

```bash
python3 /workspace/check_smoke.py
```

Note that `/workspace/check_smoke.py` covers only two tiny nominal sanity cases and does not test the full hidden adversarial clinical cohort; build your own thorough validation suite covering every regime and Dual-Lock criterion in `/workspace/CONTRACT.md`.
