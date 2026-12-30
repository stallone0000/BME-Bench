#!/usr/bin/env bash
set -euo pipefail
# Control 3: ML-Augmented Inverse Dynamics ONLY (Paper's ML-Augmented baseline without hybrid simulation!)
# Installs full repaired Stage 1 (FootPositionOptimizer), Stage 2 (MLP_AR COP), Stage 4 (OSQP static opt),
# and replaces Stage 3 with direct external inverse dynamics (NO coupled direct-collocation simulation).
WS="${WORKSPACE_DIR:-/workspace}"
SOL_DIR="${SOL_DIR:-/sol_ro}"

WORKSPACE_DIR="${WS}" bash "${SOL_DIR}/solve.sh" >/dev/null

cat <<'PY' > "${WS}/gait_dynamics/direct_collocation/hybrid_tracker.py"
"""ML-Augmented inverse dynamics baseline (no hybrid direct-collocation physics coupling)."""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np
from gait_dynamics.direct_collocation.utils_ocp import filterDataFrame, filterNumpyArray, getGRF_forTracking, interpolateDataFrame
from gait_dynamics.mot_io import load_ik_mot
from gait_dynamics.multibody_rnea import JOINT_INDEX, JOINTS_23, MusculoskeletalModel23

def run_hybrid_tracking(
    model: MusculoskeletalModel23,
    ik_mot_path: str,
    grf_mot_path: str,
    trc_path: str,
    trial_meta: Dict,
    refined_kinematics: Optional[Dict] = None,
    cop_prediction: Optional[Dict] = None,
) -> Dict[str, np.ndarray]:
    t_start, t_end = [float(x) for x in trial_meta["time_window"]]
    N = int(trial_meta["n_mesh"])
    t_grid = np.linspace(t_start, t_end, N + 1)
    h = float(t_grid[1] - t_grid[0])

    ik_df = load_ik_mot(ik_mot_path, joints=JOINTS_23, to_radians=True)
    if refined_kinematics is not None:
        off_y = np.interp(ik_df["time"].to_numpy(dtype=float), refined_kinematics["time"], refined_kinematics["offset_y"])
        ik_df["pelvis_ty"] = ik_df["pelvis_ty"].to_numpy(dtype=float) + off_y
    ik_filt = filterDataFrame(ik_df, cutoff_frequency=6.0)
    ik_interp = interpolateDataFrame(ik_filt, t_start, t_end, N + 1)

    q = np.vstack([ik_interp[j].to_numpy(dtype=float) for j in JOINTS_23])
    q[JOINT_INDEX["mtp_angle_l"]] = 0.0
    q[JOINT_INDEX["mtp_angle_r"]] = 0.0
    q[JOINT_INDEX["knee_angle_l"]] = np.maximum(q[JOINT_INDEX["knee_angle_l"]], 0.02)
    q[JOINT_INDEX["knee_angle_r"]] = np.maximum(q[JOINT_INDEX["knee_angle_r"]], 0.02)
    qd = np.gradient(q, h, axis=1)
    qdd = np.gradient(qd, h, axis=1)

    grf_df = getGRF_forTracking(grf_mot_path)
    t_src = grf_df["time"].to_numpy(dtype=float)
    grf_r = np.vstack([np.interp(t_grid, t_src, filterNumpyArray(grf_df[f"grf_r_{c}"].to_numpy(), t_src, 8.0)) for c in "xyz"])
    grf_l = np.vstack([np.interp(t_grid, t_src, filterNumpyArray(grf_df[f"grf_l_{c}"].to_numpy(), t_src, 8.0)) for c in "xyz"])
    grf_r[1] = np.maximum(0.0, grf_r[1])
    grf_l[1] = np.maximum(0.0, grf_l[1])

    t_cop = cop_prediction["time"]
    cop_r = np.vstack([np.interp(t_grid, t_cop, cop_prediction["cop_r_world"][c]) for c in range(3)])
    cop_l = np.vstack([np.interp(t_grid, t_cop, cop_prediction["cop_l_world"][c]) for c in range(3)])

    id_res = model.eval_inverse_dynamics_external(q, qd, qdd, grf_r, cop_r, grf_l, cop_l)
    eval_leg = str(trial_meta["eval_leg"]).lower()
    rxn_eval = id_res["rxn_l"] if eval_leg == "l" else id_res["rxn_r"]
    mom10 = model.extract_10dof_moments(id_res["tau"], rxn_eval, eval_leg)

    return {
        "time": t_grid,
        "q": q, "qd": qd, "qdd": qdd,
        "grf_r": grf_r, "grf_l": grf_l,
        "cop_r": cop_r, "cop_l": cop_l,
        "tau": id_res["tau"],
        "joint_moments": mom10,
        "pelvis_residual_force": id_res["pelvis_residual_force"],
        "pelvis_residual_moment": id_res["pelvis_residual_moment"],
        "rxn_eval": rxn_eval,
    }
PY
echo "Control 03 (ml_augmented_id) installed."
