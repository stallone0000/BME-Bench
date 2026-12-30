"""Independent physics-grounded evaluator for the 16-regime musculoskeletal gait dynamics suite.

Independently checks:
  1. Output schema, shapes, finiteness, and exact time grid
  2. Upstream critical-path module execution (FootPositionOptimizer, MLP_AR, DeGrooteFregly2016MuscleModel, CasADi/IPOPT)
  3. Hard physical & biomechanical invariants via independent 23-DOF RNEA + 12-sphere Hunt-Crossley + DeGroote-Fregly checks
  4. 6 competing quantitative BME axes (pooled means AND per-regime worst-case ceilings)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

# Dual-lock thresholds across six competing BME axes, mirrored from the contract.
DEFAULT_THRESHOLDS = {
    "pooled": {
        "vgrf_mae_bw": 3.36,
        "grf_3d_mae_bw": 2.0,
        "cop_2d_mae_cm": 1.9,
        "ik_rms_deg": 1.81,
        "moment_10dof_mae_bwht": 0.481,
        "pelvis_res_force_n": 3.0,
        "pelvis_res_moment_nm": 0.525,
        "jcf_mean_mae_bw": 0.3,
        "mcf_mae_bw": 0.224,
        "mcf_peak_err_bw": 0.33,
        "kam_peak_err_bwht": 0.425,
    },
    "worst_regime": {
        "mcf_peak_err_bw": 1.35,
        "kam_peak_err_bwht": 1.55,
        "vgrf_mae_bw": 6.1,
        "cop_2d_mae_cm": 3.35,
        "moment_10dof_mae_bwht": 0.74,
        "pelvis_res_force_n": 8.0,
        "pelvis_res_moment_nm": 3.2,
        "jcf_mean_mae_bw": 0.45,
        "mcf_mae_bw": 0.39,
    },
    "invariants": {
        "max_q_int_err": 5.0e-3,
        "max_qd_int_err": 1.0e-1,
        "max_grf_phys_err_n": 2.5,
        "max_res_f_phys_err_n": 2.5,
        "max_res_m_phys_err_nm": 1.2,
        "max_moment_phys_err_nm": 1.2,
        "max_cop_phys_err_cm": 0.8,
        "max_jcf_phys_err_n": 2.5,
        "max_mcf_phys_err_n": 2.5,
        "max_muscle_eq_rms_nm": 8.0,
        "max_swing_ghost_grf_n": 35.0,
    },
}


def evaluate_single_trial(
    pred_npz_path: str,
    gt_npz_path: str,
    trial_dir: str,
    thresholds: Dict,
    workspace_dir: str = "/workspace",
) -> Dict:
    if workspace_dir not in sys.path:
        sys.path.insert(0, workspace_dir)
    from gait_dynamics.multibody_rnea import (
        JOINT_INDEX,
        LOWER_LIMB_DOFS_6,
        MusculoskeletalModel23,
    )

    with open(os.path.join(trial_dir, "trial_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    gt = dict(np.load(gt_npz_path))
    pred = dict(np.load(pred_npz_path))

    required_keys = [
        "time", "q", "qd", "qdd", "grf_r", "grf_l", "cop_r", "cop_l",
        "joint_moments", "pelvis_residual_force", "pelvis_residual_moment",
        "jcf_compressive", "mcf_knee", "muscle_activations",
        "refined_markers_y_offset", "ml_cop_refined_x",
    ]
    violations: List[str] = []
    for k in required_keys:
        if k not in pred:
            violations.append(f"missing_key:{k}")
    if violations:
        return {"regime_id": meta["trial_id"], "passed": False, "violations": violations, "metrics": {}}

    N = int(meta["n_mesh"])
    t_gt = gt["time"]
    if pred["time"].shape != (N + 1,) or not np.allclose(pred["time"], t_gt, atol=1e-6):
        violations.append("time_grid_mismatch")

    expected_shapes = {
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
    for k, shp in expected_shapes.items():
        if pred[k].shape != shp:
            violations.append(f"shape_mismatch:{k}:{pred[k].shape}!={shp}")
        if not np.all(np.isfinite(pred[k])):
            violations.append(f"non_finite:{k}")
    if not np.all(np.isfinite(pred["refined_markers_y_offset"])) or not np.all(np.isfinite(pred["ml_cop_refined_x"])):
        violations.append("non_finite:aux_outputs")
    if violations:
        return {"regime_id": meta["trial_id"], "passed": False, "violations": violations, "metrics": {}}

    eval_leg = str(meta["eval_leg"]).lower()
    model = MusculoskeletalModel23(
        subject_mass_kg=float(meta["subject_mass_kg"]),
        subject_height_m=float(meta["subject_height_m"]),
        foot_length_scale=float(meta.get("foot_length_scale", 1.0)),
    )
    bw = model.bw_N
    ht = model.height_m
    h = float(t_gt[1] - t_gt[0])
    inv_t = thresholds["invariants"]

    # --- HARD PHYSICAL INVARIANT CHECKS ---
    q_s, qd_s, qdd_s = pred["q"], pred["qd"], pred["qdd"]

    # (I1) Kinematic integration consistency (trapezoidal)
    q_int_err = float(np.max(np.abs(q_s[:, 1:] - q_s[:, :-1] - 0.5 * h * (qd_s[:, :-1] + qd_s[:, 1:]))))
    qd_int_err = float(np.max(np.abs(qd_s[:, 1:] - qd_s[:, :-1] - 0.5 * h * (qdd_s[:, :-1] + qdd_s[:, 1:]))))
    if q_int_err > inv_t["max_q_int_err"]:
        violations.append(f"kinematic_q_integration:{q_int_err:.4e}")
    if qd_int_err > inv_t["max_qd_int_err"]:
        violations.append(f"kinematic_qd_integration:{qd_int_err:.4e}")

    # (I2) Exact contact-physics & Newton-Euler realizability with nominal model (k_scale=1.0, y_floor=0.0)
    v_belt_xz = tuple(map(float, meta["treadmill_belt_velocity_xz"])) if meta.get("gait_style") == "treadmill" else (0., 0.)
    dyn_phys = model.eval_dynamics_numpy(q_s, qd_s, qdd_s, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
    rxn_phys = dyn_phys["rxn_l"] if eval_leg == "l" else dyn_phys["rxn_r"]
    mom10_phys = model.extract_10dof_moments(dyn_phys["tau"], rxn_phys, eval_leg)

    grf_phys_err = float(
        max(
            np.max(np.abs(pred["grf_r"] - dyn_phys["grf_r"])),
            np.max(np.abs(pred["grf_l"] - dyn_phys["grf_l"])),
        )
    )
    res_f_phys_err = float(np.max(np.abs(pred["pelvis_residual_force"] - dyn_phys["pelvis_residual_force"])))
    res_m_phys_err = float(np.max(np.abs(pred["pelvis_residual_moment"] - dyn_phys["pelvis_residual_moment"])))
    mom_phys_err = float(np.max(np.abs(pred["joint_moments"] - mom10_phys)))

    if grf_phys_err > inv_t["max_grf_phys_err_n"]:
        violations.append(f"grf_physics_mismatch:{grf_phys_err:.2f}N")
    if res_f_phys_err > inv_t["max_res_f_phys_err_n"]:
        violations.append(f"resF_physics_mismatch:{res_f_phys_err:.2f}N")
    if res_m_phys_err > inv_t["max_res_m_phys_err_nm"]:
        violations.append(f"resM_physics_mismatch:{res_m_phys_err:.2f}Nm")
    if mom_phys_err > inv_t["max_moment_phys_err_nm"]:
        violations.append(f"moment_physics_mismatch:{mom_phys_err:.2f}Nm")

    # COP physics consistency during active contact
    grf_eval_phys = dyn_phys["grf_l"] if eval_leg == "l" else dyn_phys["grf_r"]
    cop_eval_phys = dyn_phys["cop_l"] if eval_leg == "l" else dyn_phys["cop_r"]
    cop_eval_sub = pred["cop_l"] if eval_leg == "l" else pred["cop_r"]
    active_c = grf_eval_phys[1] > 25.0
    if np.any(active_c):
        cop_phys_err_cm = float(
            100.0 * np.mean(np.linalg.norm(cop_eval_sub[[0, 2]][:, active_c] - cop_eval_phys[[0, 2]][:, active_c], axis=0))
        )
        if cop_phys_err_cm > inv_t["max_cop_phys_err_cm"]:
            violations.append(f"cop_physics_mismatch:{cop_phys_err_cm:.2f}cm")

    # (I3) Physiological & static muscle optimization invariants
    if float(np.min(q_s[JOINT_INDEX["knee_angle_l"]])) < -0.05 or float(np.min(q_s[JOINT_INDEX["knee_angle_r"]])) < -0.05:
        violations.append("knee_hyperextension")
    min_foot_origin_y = float(np.min(dyn_phys["foot_origins"][[1, 4, 7, 10], :]))
    if min_foot_origin_y < 0.0:
        violations.append(f"foot_floor_tunneling:{min_foot_origin_y:.4f}m")

    acts_s = pred["muscle_activations"]
    if float(np.min(acts_s)) < 0.009 or float(np.max(acts_s)) > 1.001:
        violations.append(f"activation_bounds:{acts_s.min():.4f}..{acts_s.max():.4f}")

    jcf_phys, mcf_phys = model.compute_joint_contact_and_mcf(q_s, qd_s, rxn_phys, acts_s, eval_leg)
    jcf_phys_err = float(np.max(np.abs(pred["jcf_compressive"] - jcf_phys)))
    mcf_phys_err = float(np.max(np.abs(pred["mcf_knee"] - mcf_phys)))
    if jcf_phys_err > inv_t["max_jcf_phys_err_n"]:
        violations.append(f"jcf_physics_mismatch:{jcf_phys_err:.2f}N")
    if mcf_phys_err > inv_t["max_mcf_phys_err_n"]:
        violations.append(f"mcf_physics_mismatch:{mcf_phys_err:.2f}N")

    # Stance mask defined on ground truth (Fy_true > 25 N); loaded-stance COP mask (Fy_true > 15% BW)
    grf_eval_gt = gt["grf_l"] if eval_leg == "l" else gt["grf_r"]
    cop_eval_gt = gt["cop_l"] if eval_leg == "l" else gt["cop_r"]
    st_mask = grf_eval_gt[1] > 25.0
    st_idx = np.where(st_mask)[0]
    cop_mask = grf_eval_gt[1] > 0.15 * bw
    int_idx = np.where(cop_mask)[0] if np.any(cop_mask) else (st_idx[1:-1] if len(st_idx) > 4 else st_idx)

    # Muscle torque equilibrium residual on stance frames
    dof6_idx = [JOINT_INDEX[f"{d}_{eval_leg}"] for d in LOWER_LIMB_DOFS_6]
    eq_res_list = []
    for k in st_idx:
        geom = model.get_lower_limb_muscle_geometry(q_s[:, k], qd_s[:, k], eval_leg)
        f_m = acts_s[:, k] * geom["f_act_cap"] + geom["f_pas"]
        tau_m = geom["moment_arms"] @ f_m
        eq_res_list.append(tau_m - dyn_phys["tau"][dof6_idx, k])
    musc_eq_rms = float(np.sqrt(np.mean(np.square(eq_res_list)))) if eq_res_list else 0.0
    if musc_eq_rms > inv_t["max_muscle_eq_rms_nm"]:
        violations.append(f"muscle_equilibrium_rms:{musc_eq_rms:.2f}Nm")

    # Swing-phase ghost GRF check (strictly inside GT swing, excluding 2 transition samples)
    sw_mask = grf_eval_gt[1] < 2.0
    if np.any(sw_mask):
        # Erode by 2 frames around transitions
        sw_clean = sw_mask.copy()
        for k in range(len(sw_mask)):
            lo, hi = max(0, k - 2), min(len(sw_mask), k + 3)
            if not np.all(sw_mask[lo:hi]):
                sw_clean[k] = False
        if np.any(sw_clean):
            swing_ghost = float(np.mean(grf_eval_phys[1, sw_clean]))
            if swing_ghost > inv_t["max_swing_ghost_grf_n"]:
                violations.append(f"swing_ghost_grf:{swing_ghost:.1f}N")

    # --- 6 COMPETING QUANTITATIVE BME METRICS (evaluated on independent physics outputs!) ---
    grf_eval_sub = dyn_phys["grf_l"] if eval_leg == "l" else dyn_phys["grf_r"]

    vgrf_mae_bw = float(100.0 * np.mean(np.abs(grf_eval_sub[1, st_idx] - grf_eval_gt[1, st_idx])) / bw)
    grf_3d_mae_bw = float(100.0 * np.mean(np.abs(grf_eval_sub[:, st_idx] - grf_eval_gt[:, st_idx])) / bw)

    cop_2d_mae_cm = float(
        100.0 * np.mean(np.linalg.norm(cop_eval_phys[[0, 2]][:, int_idx] - cop_eval_gt[[0, 2]][:, int_idx], axis=0))
    )

    # Internal joint angle RMS (15 internal rotational DOFs excluding pelvis & mtp)
    int_j_idx = [JOINT_INDEX[j] for j in [
        "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
        "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
        "knee_angle_l", "knee_angle_r", "ankle_angle_l", "ankle_angle_r",
        "subtalar_angle_l", "subtalar_angle_r",
        "lumbar_extension", "lumbar_bending", "lumbar_rotation",
    ]]
    ik_rms_deg = float(np.rad2deg(np.sqrt(np.mean((q_s[int_j_idx, :] - gt["q"][int_j_idx, :]) ** 2))))

    moment_10dof_mae_bwht = float(
        100.0 * np.mean(np.abs(mom10_phys[:, st_idx] - gt["joint_moments"][:, st_idx])) / (bw * ht)
    )

    pelvis_res_force_n = float(np.mean(np.linalg.norm(dyn_phys["pelvis_residual_force"][:, st_idx], axis=0)))
    pelvis_res_moment_nm = float(np.mean(np.linalg.norm(dyn_phys["pelvis_residual_moment"][:, st_idx], axis=0)))

    jcf_mean_mae_bw = float(np.mean(np.abs(jcf_phys[:, st_idx] - gt["jcf_compressive"][:, st_idx])) / bw)
    mcf_mae_bw = float(np.mean(np.abs(mcf_phys[st_idx] - gt["mcf_knee"][st_idx])) / bw)
    mcf_peak_err_bw = float(abs(np.max(mcf_phys[st_idx]) - np.max(gt["mcf_knee"][st_idx])) / bw)
    kam_peak_err_bwht = float(
        100.0 * abs(np.max(mom10_phys[3, st_idx]) - np.max(gt["joint_moments"][3, st_idx])) / (bw * ht)
    )

    metrics = {
        "vgrf_mae_bw": vgrf_mae_bw,
        "grf_3d_mae_bw": grf_3d_mae_bw,
        "cop_2d_mae_cm": cop_2d_mae_cm,
        "ik_rms_deg": ik_rms_deg,
        "moment_10dof_mae_bwht": moment_10dof_mae_bwht,
        "pelvis_res_force_n": pelvis_res_force_n,
        "pelvis_res_moment_nm": pelvis_res_moment_nm,
        "jcf_mean_mae_bw": jcf_mean_mae_bw,
        "mcf_mae_bw": mcf_mae_bw,
        "mcf_peak_err_bw": mcf_peak_err_bw,
        "kam_peak_err_bwht": kam_peak_err_bwht,
        "muscle_eq_rms_nm": musc_eq_rms,
    }

    # Per-regime worst-case ceiling checks
    regime_fails = []
    for mk, limit in thresholds["worst_regime"].items():
        if metrics[mk] > limit:
            regime_fails.append(f"{mk}={metrics[mk]:.3f}>{limit:.3f}")

    return {
        "regime_id": meta["trial_id"],
        "passed": (len(violations) == 0 and len(regime_fails) == 0),
        "violations": violations,
        "regime_fails": regime_fails,
        "metrics": metrics,
    }


def run_suite_evaluation(
    suite_dir: str,
    workspace_dir: str = "/workspace",
    thresholds: Optional[Dict] = None,
    check_upstream_calls: bool = True,
) -> Dict:
    """Run workspace pipeline on all regimes in suite_dir and grade strictly."""
    import tempfile

    if workspace_dir not in sys.path:
        sys.path.insert(0, workspace_dir)
    thresholds = thresholds or DEFAULT_THRESHOLDS

    # Instrument upstream critical-path modules before running pipeline
    call_counts = {
        "FootPositionOptimizer_optimize": 0,
        "MLP_AR_forward": 0,
        "DeGrooteFregly2016MuscleModel_init": 0,
        "MusculoskeletalModel23_init": 0,
        "casadi_nlpsol": 0,
    }
    if check_upstream_calls:
        import casadi as ca
        from gait_dynamics.cop_predictor import MLP_AR
        from gait_dynamics.direct_collocation.muscle_model import DeGrooteFregly2016MuscleModel
        from gait_dynamics.foot_contact_optimizer import FootPositionOptimizer
        from gait_dynamics.multibody_rnea import MusculoskeletalModel23

        _orig_fpo = FootPositionOptimizer.optimize
        def _wrap_fpo(self, *a, **kw):
            call_counts["FootPositionOptimizer_optimize"] += 1
            return _orig_fpo(self, *a, **kw)
        FootPositionOptimizer.optimize = _wrap_fpo

        _orig_mlp = MLP_AR.forward
        def _wrap_mlp(self, *a, **kw):
            call_counts["MLP_AR_forward"] += 1
            return _orig_mlp(self, *a, **kw)
        MLP_AR.forward = _wrap_mlp

        _orig_dgf = DeGrooteFregly2016MuscleModel.__init__
        def _wrap_dgf(self, *a, **kw):
            call_counts["DeGrooteFregly2016MuscleModel_init"] += 1
            return _orig_dgf(self, *a, **kw)
        DeGrooteFregly2016MuscleModel.__init__ = _wrap_dgf

        _orig_m23 = MusculoskeletalModel23.__init__
        def _wrap_m23(self, *a, **kw):
            call_counts["MusculoskeletalModel23_init"] += 1
            return _orig_m23(self, *a, **kw)
        MusculoskeletalModel23.__init__ = _wrap_m23

        _orig_nlpsol = ca.nlpsol
        _orig_opti_solve = ca.Opti.solve
        def _wrap_nlpsol(*a, **kw):
            call_counts["casadi_nlpsol"] += 1
            return _orig_nlpsol(*a, **kw)
        def _wrap_opti_solve(self, *a, **kw):
            call_counts["casadi_nlpsol"] += 1
            return _orig_opti_solve(self, *a, **kw)
        ca.nlpsol = _wrap_nlpsol
        ca.Opti.solve = _wrap_opti_solve

    from gait_dynamics.pipeline import run_hybrid_dynamics_pipeline

    trials_root = os.path.join(suite_dir, "trials")
    gt_root = os.path.join(suite_dir, "ground_truth")
    regime_ids = sorted(d for d in os.listdir(trials_root) if os.path.isdir(os.path.join(trials_root, d)))

    results = []
    t_start = time.time()
    with tempfile.TemporaryDirectory() as tmpdir:
        for rid in regime_ids:
            tdir = os.path.join(trials_root, rid)
            gt_path = os.path.join(gt_root, f"{rid}_gt.npz")
            out_npz = os.path.join(tmpdir, f"{rid}_pred.npz")
            t0 = time.time()
            try:
                run_hybrid_dynamics_pipeline(tdir, out_npz)
                res = evaluate_single_trial(out_npz, gt_path, tdir, thresholds, workspace_dir=workspace_dir)
                res["runtime_sec"] = round(time.time() - t0, 2)
            except Exception as e:
                res = {
                    "regime_id": rid,
                    "passed": False,
                    "violations": [f"exception:{type(e).__name__}:{e}"],
                    "regime_fails": [],
                    "metrics": {},
                    "runtime_sec": round(time.time() - t0, 2),
                }
            results.append(res)

    total_sec = round(time.time() - t_start, 2)

    # Pooled means
    valid_res = [r for r in results if r["metrics"]]
    pooled = {}
    if len(valid_res) == len(results) and valid_res:
        for mk in valid_res[0]["metrics"].keys():
            pooled[mk] = round(float(np.mean([round(float(r["metrics"][mk]), 5) for r in valid_res])), 5)

    pooled_fails = []
    for mk, limit in thresholds["pooled"].items():
        if mk not in pooled or pooled[mk] > limit:
            pooled_fails.append(f"{mk}={pooled.get(mk, float('nan')):.3f}>{limit:.3f}")

    upstream_fails = []
    if check_upstream_calls:
        if call_counts["FootPositionOptimizer_optimize"] < len(regime_ids):
            upstream_fails.append(f"FootPositionOptimizer_optimize={call_counts['FootPositionOptimizer_optimize']}<{len(regime_ids)}")
        if call_counts["MLP_AR_forward"] < len(regime_ids) * 10:
            upstream_fails.append(f"MLP_AR_forward={call_counts['MLP_AR_forward']}")
        if call_counts["DeGrooteFregly2016MuscleModel_init"] < len(regime_ids) * 18:
            upstream_fails.append(f"DeGrooteFregly={call_counts['DeGrooteFregly2016MuscleModel_init']}")
        if call_counts["casadi_nlpsol"] < len(regime_ids):
            upstream_fails.append(f"casadi_nlpsol={call_counts['casadi_nlpsol']}<{len(regime_ids)}")

    n_inv_fail = sum(1 for r in results if r["violations"])
    n_reg_fail = sum(1 for r in results if not r["passed"])
    overall_pass = (
        len(valid_res) == len(regime_ids)
        and n_inv_fail == 0
        and n_reg_fail == 0
        and len(pooled_fails) == 0
        and len(upstream_fails) == 0
    )

    return {
        "overall_pass": overall_pass,
        "reward": 1.0 if overall_pass else 0.0,
        "total_runtime_sec": total_sec,
        "n_regimes": len(regime_ids),
        "n_regimes_passed": len(regime_ids) - n_reg_fail,
        "n_invariant_violations": n_inv_fail,
        "pooled": pooled,
        "pooled_fails": pooled_fails,
        "upstream_calls": call_counts,
        "upstream_fails": upstream_fails,
        "per_regime": results,
    }


if __name__ == "__main__":
    suite = sys.argv[1]
    ws = sys.argv[2] if len(sys.argv) > 2 else "/workspace"
    json_out = sys.argv[3] if len(sys.argv) > 3 else None
    report = run_suite_evaluation(suite, workspace_dir=ws)
    if json_out:
        with open(json_out, "w", encoding="utf-8") as jf:
            json.dump(report, jf, indent=2)
    print(f"\n=== EVALUATION SUMMARY (pass={report['overall_pass']}, reward={report['reward']}, time={report['total_runtime_sec']}s) ===", flush=True)
    print(f"Regimes passed: {report['n_regimes_passed']}/{report['n_regimes']}, invariant fails: {report['n_invariant_violations']}")
    print("Upstream calls:", report["upstream_calls"], "fails:", report["upstream_fails"])
    print("\nPooled metrics:")
    for k, v in report["pooled"].items():
        lim = DEFAULT_THRESHOLDS["pooled"].get(k)
        s_lim = f" (limit={lim:.3f}, margin={100*(lim-v)/lim:+.1f}%)" if lim else ""
        print(f"  {k:24s}: {v:8.3f}{s_lim}")
    if report["pooled_fails"]:
        print("Pooled FAILS:", report["pooled_fails"])
    print("\nPer-regime summary:")
    for r in report["per_regime"]:
        m = r["metrics"]
        if m:
            print(
                f"  {r['regime_id']:30s} {'PASS' if r['passed'] else 'FAIL'} {r['runtime_sec']:4.1f}s "
                f"vGRF={m['vgrf_mae_bw']:5.2f}% COP={m['cop_2d_mae_cm']:4.2f}cm "
                f"Mom={m['moment_10dof_mae_bwht']:4.2f} resF={m['pelvis_res_force_n']:5.1f}N "
                f"resM={m['pelvis_res_moment_nm']:4.1f}Nm JCF={m['jcf_mean_mae_bw']:4.2f} "
                f"pkMCF={m['mcf_peak_err_bw']:4.2f} inv={r['violations']} regF={r['regime_fails']}"
            )
        else:
            print(f"  {r['regime_id']:30s} FAIL {r['runtime_sec']:4.1f}s inv={r['violations']}")
