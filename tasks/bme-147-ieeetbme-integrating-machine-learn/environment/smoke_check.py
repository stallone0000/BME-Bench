"""Public sanity check on the minimal smoke fixture (smoke_data/smoke_trial_01).

Verifies interface, output .npz schema, shapes, finiteness, and basic physical
consistency on a single nominal trial. Passing this sanity check does NOT
guarantee passing the full hidden multi-regime evaluation suite.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

from gait_dynamics.multibody_rnea import JOINT_INDEX, LOWER_LIMB_DOFS_6, MusculoskeletalModel23
from gait_dynamics.pipeline import run_hybrid_dynamics_pipeline


def main() -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    trial_dir = os.path.join(root, "smoke_data", "smoke_trial_01")
    with open(os.path.join(trial_dir, "trial_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "smoke_out.npz")
        run_hybrid_dynamics_pipeline(trial_dir, out_path)
        data = dict(np.load(out_path))

    N = int(meta["n_mesh"])
    t_start, t_end = [float(x) for x in meta["time_window"]]
    t_expected = np.linspace(t_start, t_end, N + 1)
    h = float(t_expected[1] - t_expected[0])

    expected_shapes = {
        "time": (N + 1,),
        "q": (23, N + 1),
        "qd": (23, N + 1),
        "qdd": (23, N + 1),
        "grf_r": (3, N + 1),
        "grf_l": (3, N + 1),
        "cop_r": (3, N + 1),
        "cop_l": (3, N + 1),
        "joint_moments": (10, N + 1),
        "pelvis_residual_force": (3, N + 1),
        "pelvis_residual_moment": (3, N + 1),
        "jcf_compressive": (3, N + 1),
        "mcf_knee": (N + 1,),
        "muscle_activations": (18, N + 1),
    }
    errors = []
    for k, shp in expected_shapes.items():
        if k not in data:
            errors.append(f"Missing key: {k}")
            continue
        if data[k].shape != shp:
            errors.append(f"Wrong shape for {k}: {data[k].shape} != {shp}")
        if not np.all(np.isfinite(data[k])):
            errors.append(f"Non-finite values in {k}")
    for k in ("refined_markers_y_offset", "ml_cop_refined_x"):
        if k not in data or not np.all(np.isfinite(data[k])):
            errors.append(f"Missing or non-finite aux key: {k}")

    if not errors and not np.allclose(data["time"], t_expected, atol=1e-6):
        errors.append("Time vector does not match np.linspace(t_start, t_end, n_mesh + 1)")

    if not errors:
        q, qd, qdd = data["q"], data["qd"], data["qdd"]
        q_int = float(np.max(np.abs(q[:, 1:] - q[:, :-1] - 0.5 * h * (qd[:, :-1] + qd[:, 1:]))))
        qd_int = float(np.max(np.abs(qd[:, 1:] - qd[:, :-1] - 0.5 * h * (qdd[:, :-1] + qdd[:, 1:]))))
        if q_int > 5e-3:
            errors.append(f"Kinematic q trapezoidal integration error too high: {q_int:.4e}")
        if qd_int > 1e-1:
            errors.append(f"Kinematic qd trapezoidal integration error too high: {qd_int:.4e}")

        model = MusculoskeletalModel23(
            subject_mass_kg=float(meta["subject_mass_kg"]),
            subject_height_m=float(meta["subject_height_m"]),
            foot_length_scale=float(meta.get("foot_length_scale", 1.0)),
        )
        eval_leg = str(meta["eval_leg"]).lower()
        v_belt_xz = tuple(float(x) for x in meta.get("treadmill_belt_velocity_xz", [0.0, 0.0]))
        dyn = model.eval_dynamics_numpy(q, qd, qdd, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
        if float(np.min(dyn["foot_origins"][[1, 4, 7, 10], :])) < 0.0:
            errors.append("Foot segment origin penetrated below floor plane (< 0.000 m)")
        rxn = dyn["rxn_l"] if eval_leg == "l" else dyn["rxn_r"]
        mom10 = model.extract_10dof_moments(dyn["tau"], rxn, eval_leg)
        grf_err = float(max(np.max(np.abs(data["grf_r"] - dyn["grf_r"])), np.max(np.abs(data["grf_l"] - dyn["grf_l"]))))
        res_f_mean = float(np.mean(np.linalg.norm(dyn["pelvis_residual_force"], axis=0)))
        res_m_mean = float(np.mean(np.linalg.norm(dyn["pelvis_residual_moment"], axis=0)))
        mom_err = float(np.max(np.abs(data["joint_moments"] - mom10)))
        jcf_chk, mcf_chk = model.compute_joint_contact_and_mcf(q, qd, rxn, data["muscle_activations"], eval_leg)
        jcf_err = float(np.max(np.abs(data["jcf_compressive"] - jcf_chk)))
        mcf_err = float(np.max(np.abs(data["mcf_knee"] - mcf_chk)))

        # Muscle equilibrium check
        dof6 = [JOINT_INDEX[f"{d}_{eval_leg}"] for d in LOWER_LIMB_DOFS_6]
        eq_res = []
        for k in range(N + 1):
            g = model.get_lower_limb_muscle_geometry(q[:, k], qd[:, k], eval_leg)
            fm = data["muscle_activations"][:, k] * g["f_act_cap"] + g["f_pas"]
            eq_res.append(g["moment_arms"] @ fm - dyn["tau"][dof6, k])
        eq_rms = float(np.sqrt(np.mean(np.square(eq_res))))

        print(
            f"Smoke diagnostics: q_int={q_int:.2e}, qd_int={qd_int:.2e}, "
            f"grf_phys_err={grf_err:.2f}N, mom_phys_err={mom_err:.2f}Nm, "
            f"jcf_err={jcf_err:.2f}N, mcf_err={mcf_err:.2f}N, musc_eq_rms={eq_rms:.2f}Nm, "
            f"mean_resF={res_f_mean:.1f}N, mean_resM={res_m_mean:.2f}Nm"
        )
        if grf_err > 2.5 or mom_err > 1.2 or jcf_err > 2.5 or mcf_err > 2.5:
            errors.append("Physics realizability mismatch between (q, qd, qdd, activations) and reported kinetics")
        if eq_rms > 8.0:
            errors.append(f"Static muscle torque equilibrium RMS too large: {eq_rms:.2f} Nm")
        if res_f_mean > 60.0 or res_m_mean > 15.0:
            errors.append(f"Pelvis residuals too large on smoke trial: F={res_f_mean:.1f}N, M={res_m_mean:.1f}Nm")

    if errors:
        print("SMOKE CHECK FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print("SMOKE CHECK PASSED (schema & basic physics verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
