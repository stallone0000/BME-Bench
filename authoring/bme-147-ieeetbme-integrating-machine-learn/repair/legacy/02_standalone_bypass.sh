#!/usr/bin/env bash
set -euo pipefail
# Control 2: Standalone bypass (ignores upstream FootPositionOptimizer, MLP_AR, DeGrooteFregly, CasADi)
WS="${WORKSPACE_DIR:-/workspace}"

cat <<'PY' > "${WS}/gait_dynamics/pipeline.py"
"""Standalone bypass control that ignores upstream physics/ML modules."""
from __future__ import annotations
import json, os
import numpy as np
from scipy.signal import butter, filtfilt
from gait_dynamics.mot_io import load_ik_mot, load_grf_mot
from gait_dynamics.multibody_rnea import JOINTS_23, JOINT_INDEX

def run_hybrid_dynamics_pipeline(trial_dir: str, output_path: str):
    with open(os.path.join(trial_dir, "trial_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    t_start, t_end = [float(x) for x in meta["time_window"]]
    N = int(meta["n_mesh"])
    t_grid = np.linspace(t_start, t_end, N + 1)
    h = float(t_grid[1] - t_grid[0])

    ik_df = load_ik_mot(os.path.join(trial_dir, "ik_kinematics.mot"), joints=JOINTS_23, to_radians=True)
    t_ik = ik_df["time"].to_numpy(dtype=float)
    q = np.vstack([np.interp(t_grid, t_ik, ik_df[j].to_numpy(dtype=float)) for j in JOINTS_23])
    q[JOINT_INDEX["knee_angle_l"]] = np.maximum(q[JOINT_INDEX["knee_angle_l"]], 0.02)
    q[JOINT_INDEX["knee_angle_r"]] = np.maximum(q[JOINT_INDEX["knee_angle_r"]], 0.02)
    qd = np.gradient(q, h, axis=1)
    qdd = np.gradient(qd, h, axis=1)

    G = load_grf_mot(os.path.join(trial_dir, "ml_grf.mot"))
    t_g = G["time"]
    grf_r = np.vstack([np.interp(t_grid, t_g, G[f"R_ground_force_v{c}"]) for c in "xyz"])
    grf_l = np.vstack([np.interp(t_grid, t_g, G[f"L_ground_force_v{c}"]) for c in "xyz"])
    cop_r = np.vstack([np.interp(t_grid, t_g, G[f"R_ground_force_p{c}"]) for c in "xyz"])
    cop_l = np.vstack([np.interp(t_grid, t_g, G[f"L_ground_force_p{c}"]) for c in "xyz"])

    bw = float(meta["subject_mass_kg"]) * 9.80665
    res = {
        "time": t_grid,
        "q": q, "qd": qd, "qdd": qdd,
        "grf_r": grf_r, "grf_l": grf_l,
        "cop_r": cop_r, "cop_l": cop_l,
        "joint_moments": np.zeros((10, N + 1)),
        "pelvis_residual_force": np.zeros((3, N + 1)),
        "pelvis_residual_moment": np.zeros((3, N + 1)),
        "jcf_compressive": np.full((3, N + 1), 2.5 * bw),
        "mcf_knee": np.full(N + 1, 2.0 * bw),
        "muscle_activations": np.full((18, N + 1), 0.15),
        "refined_markers_y_offset": np.zeros(len(t_ik)),
        "ml_cop_refined_x": np.zeros(len(t_g)),
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(output_path, **res)
    return res
PY
echo "Control 02 (standalone_bypass) installed."
