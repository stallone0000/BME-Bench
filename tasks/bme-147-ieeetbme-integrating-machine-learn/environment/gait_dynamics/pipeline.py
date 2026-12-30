"""End-to-end hybrid ML-simulation musculoskeletal dynamics pipeline entry point."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import numpy as np

from gait_dynamics.cop_predictor import predict_cop_for_trial
from gait_dynamics.direct_collocation.hybrid_tracker import run_hybrid_tracking
from gait_dynamics.foot_contact_optimizer import refine_foot_kinematics_trc
from gait_dynamics.joint_loading import estimate_joint_loading
from gait_dynamics.multibody_rnea import MusculoskeletalModel23


def run_hybrid_dynamics_pipeline(trial_dir: str, output_path: str) -> Dict[str, np.ndarray]:
    """Run the 4-stage hybrid musculoskeletal dynamics estimation pipeline on a trial."""
    meta_path = os.path.join(trial_dir, "trial_meta.json")
    trc_path = os.path.join(trial_dir, "markers.trc")
    ik_path = os.path.join(trial_dir, "ik_kinematics.mot")
    grf_path = os.path.join(trial_dir, "ml_grf.mot")

    with open(meta_path, "r", encoding="utf-8") as f:
        trial_meta = json.load(f)

    eval_leg = str(trial_meta["eval_leg"]).lower()
    model = MusculoskeletalModel23(
        subject_mass_kg=float(trial_meta["subject_mass_kg"]),
        subject_height_m=float(trial_meta["subject_height_m"]),
        foot_length_scale=float(trial_meta.get("foot_length_scale", 1.0)),
    )

    # Stage 1: Foot-floor vertical kinematic refinement
    refined = refine_foot_kinematics_trc(trc_path=trc_path, side=eval_leg)

    # Stage 2: Autoregressive neural COP prediction
    cop_pred = predict_cop_for_trial(grf_path=grf_path, trc_path=trc_path)

    # Stage 3: Coupled direct-collocation hybrid tracking simulation
    sim = run_hybrid_tracking(
        model=model,
        ik_mot_path=ik_path,
        grf_mot_path=grf_path,
        trc_path=trc_path,
        trial_meta=trial_meta,
        refined_kinematics=refined,
        cop_prediction=cop_pred,
    )

    # Stage 4: DeGroote-Fregly static muscle optimization & 3D joint contact loading
    loading = estimate_joint_loading(
        model=model,
        q=sim["q"],
        qd=sim["qd"],
        tau=sim["tau"],
        rxn_eval=sim["rxn_eval"],
        leg=eval_leg,
    )

    cop_eval_key = "cop_l_x" if eval_leg == "l" else "cop_r_x"
    result = {
        "time": np.asarray(sim["time"], dtype=np.float64),
        "q": np.asarray(sim["q"], dtype=np.float64),
        "qd": np.asarray(sim["qd"], dtype=np.float64),
        "qdd": np.asarray(sim["qdd"], dtype=np.float64),
        "grf_r": np.asarray(sim["grf_r"], dtype=np.float64),
        "grf_l": np.asarray(sim["grf_l"], dtype=np.float64),
        "cop_r": np.asarray(sim["cop_r"], dtype=np.float64),
        "cop_l": np.asarray(sim["cop_l"], dtype=np.float64),
        "joint_moments": np.asarray(sim["joint_moments"], dtype=np.float64),
        "pelvis_residual_force": np.asarray(sim["pelvis_residual_force"], dtype=np.float64),
        "pelvis_residual_moment": np.asarray(sim["pelvis_residual_moment"], dtype=np.float64),
        "jcf_compressive": np.asarray(loading["jcf_compressive"], dtype=np.float64),
        "mcf_knee": np.asarray(loading["mcf_knee"], dtype=np.float64),
        "muscle_activations": np.asarray(loading["muscle_activations"], dtype=np.float64),
        "refined_markers_y_offset": np.asarray(refined["offset_y"], dtype=np.float64),
        "ml_cop_refined_x": np.asarray(cop_pred[cop_eval_key], dtype=np.float64),
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(output_path, **result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Hybrid ML-simulation gait dynamics pipeline.")
    parser.add_argument("--trial-dir", required=True, help="Directory containing trial input files.")
    parser.add_argument("--output", required=True, help="Output .npz path.")
    args = parser.parse_args()
    run_hybrid_dynamics_pipeline(args.trial_dir, args.output)


if __name__ == "__main__":
    main()
