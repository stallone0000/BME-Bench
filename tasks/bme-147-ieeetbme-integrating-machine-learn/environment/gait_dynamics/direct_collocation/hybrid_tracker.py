"""Starter hybrid direct-collocation musculoskeletal tracking solver.

Implement the coupled hybrid tracking formulation here:
  1. Use refined foot-floor kinematics and heading/treadmill-consistent ML GRF & COP targets.
  2. Enforce direct-collocation kinematic integration, coordinate actuator activation
     dynamics, passive joint limit torques, and 12-sphere Hunt-Crossley contact physics.
  3. Balance kinematic tracking, robust GRF/COP tracking, and minimized pelvis residuals
     to achieve dynamic consistency across diverse gait speeds, headings, contact
     compliances, anthropometries, and ML force perturbations.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from gait_dynamics.direct_collocation.settings import get_setup
from gait_dynamics.direct_collocation.utils_ocp import (
    filterDataFrame,
    interpolateDataFrame,
)
from gait_dynamics.mot_io import load_ik_mot
from gait_dynamics.multibody_rnea import JOINTS_23, MusculoskeletalModel23


def run_hybrid_tracking(
    model: MusculoskeletalModel23,
    ik_mot_path: str,
    grf_mot_path: str,
    trc_path: str,
    trial_meta: Dict,
    refined_kinematics: Dict | None = None,
    cop_prediction: Dict | None = None,
) -> Dict[str, np.ndarray]:
    """Starter placeholder: evaluates raw unoptimized IK kinematics directly.

    Replace this with the full coupled direct-collocation hybrid trajectory optimizer.
    """
    _ = get_setup("walking_grf")
    t_start, t_end = [float(x) for x in trial_meta["time_window"]]
    n_mesh = int(trial_meta["n_mesh"])
    t_grid = np.linspace(t_start, t_end, n_mesh + 1)
    h = float(t_grid[1] - t_grid[0])

    ik_df = load_ik_mot(ik_mot_path, joints=JOINTS_23, to_radians=True)
    ik_filt = filterDataFrame(ik_df, cutoff_frequency=6.0)
    ik_interp = interpolateDataFrame(ik_filt, t_start, t_end, n_mesh + 1)

    q = np.vstack([ik_interp[j].to_numpy(dtype=float) for j in JOINTS_23])
    qd = np.gradient(q, h, axis=1)
    qdd = np.gradient(qd, h, axis=1)

    v_belt = float(trial_meta.get("treadmill_speed_mps", 0.0))
    dyn = model.eval_dynamics_numpy(q, qd, qdd, v_belt_xz=(v_belt, 0.0), k_scale=1.0)

    eval_leg = str(trial_meta["eval_leg"]).lower()
    rxn_eval = dyn["rxn_l"] if eval_leg == "l" else dyn["rxn_r"]
    moments_10 = model.extract_10dof_moments(dyn["tau"], rxn_eval, eval_leg)

    return {
        "time": t_grid,
        "q": q,
        "qd": qd,
        "qdd": qdd,
        "grf_r": dyn["grf_r"],
        "grf_l": dyn["grf_l"],
        "cop_r": dyn["cop_r"],
        "cop_l": dyn["cop_l"],
        "tau": dyn["tau"],
        "joint_moments": moments_10,
        "pelvis_residual_force": dyn["pelvis_residual_force"],
        "pelvis_residual_moment": dyn["pelvis_residual_moment"],
        "rxn_eval": rxn_eval,
    }
