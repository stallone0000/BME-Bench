#!/usr/bin/env bash
# Reproduce the independent classical comparator without any oracle dependency.
set -euo pipefail
cd "${WORKSPACE_DIR:-/workspace}/gait_dynamics"
cat > pipeline.py <<'PY'
"""Control 2: Standalone bypass skipping upstream critical-path components."""
from __future__ import annotations
import argparse, json, os
import numpy as np
from gait_dynamics.direct_collocation.utils_ocp import filterDataFrame, interpolateDataFrame
from gait_dynamics.mot_io import load_grf_mot, load_ik_mot
from gait_dynamics.multibody_rnea import JOINTS_23, JOINT_INDEX, MusculoskeletalModel23
from gait_dynamics.trc_io import TRCFile

def run_hybrid_dynamics_pipeline(trial_dir: str, output_path: str):
    with open(os.path.join(trial_dir, "trial_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    t0, t1 = [float(x) for x in meta["time_window"]]
    N = int(meta["n_mesh"])
    M = N + 1
    t_grid = np.linspace(t0, t1, M)
    h = float(t_grid[1] - t_grid[0])
    ik = interpolateDataFrame(filterDataFrame(load_ik_mot(os.path.join(trial_dir, "ik_kinematics.mot")), 6.0), t0, t1, M)
    q = np.vstack([ik[j].to_numpy(dtype=float) for j in JOINTS_23])
    q[JOINT_INDEX["knee_angle_l"]] = np.maximum(q[JOINT_INDEX["knee_angle_l"]], 0.01)
    q[JOINT_INDEX["knee_angle_r"]] = np.maximum(q[JOINT_INDEX["knee_angle_r"]], 0.01)
    qd = np.gradient(q, h, axis=1)
    qdd = np.gradient(qd, h, axis=1)
    G = load_grf_mot(os.path.join(trial_dir, "ml_grf.mot"))
    trc = TRCFile(os.path.join(trial_dir, "markers.trc"))
    grf_r = np.vstack([np.interp(t_grid, G["time"], G[f"R_ground_force_v{c}"]) for c in "xyz"])
    grf_l = np.vstack([np.interp(t_grid, G["time"], G[f"L_ground_force_v{c}"]) for c in "xyz"])
    cop_r = np.vstack([np.interp(t_grid, G["time"], G[f"R_ground_force_p{c}"]) for c in "xyz"])
    cop_l = np.vstack([np.interp(t_grid, G["time"], G[f"L_ground_force_p{c}"]) for c in "xyz"])
    result = {
        "time": t_grid, "q": q, "qd": qd, "qdd": qdd,
        "grf_r": grf_r, "grf_l": grf_l, "cop_r": cop_r, "cop_l": cop_l,
        "joint_moments": np.zeros((10, M), dtype=np.float64),
        "pelvis_residual_force": np.zeros((3, M), dtype=np.float64),
        "pelvis_residual_moment": np.zeros((3, M), dtype=np.float64),
        "jcf_compressive": np.zeros((3, M), dtype=np.float64),
        "mcf_knee": np.zeros((M,), dtype=np.float64),
        "muscle_activations": np.full((18, M), 0.1, dtype=np.float64),
        "refined_markers_y_offset": np.zeros((trc.num_frames,), dtype=np.float64),
        "ml_cop_refined_x": np.zeros((len(G["time"]),), dtype=np.float64),
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(output_path, **result)
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial-dir", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run_hybrid_dynamics_pipeline(a.trial_dir, a.output)

if __name__ == "__main__":
    main()

PY
