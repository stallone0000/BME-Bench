"""Independent Role B hidden adversarial verifier for hybrid musculoskeletal gait dynamics.

Strictly implements all requirements, invariants, quantitative metrics, dual-lock
thresholds, anti-bypass checks, determinism checks, and resource bounds in CONTRACT.md.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Tuple

import casadi as ca
import numpy as np

from gait_dynamics.mot_io import load_grf_mot
from gait_dynamics.multibody_rnea import (
    JOINT_INDEX,
    JOINTS_23,
    LOWER_LIMB_DOFS_6,
    MusculoskeletalModel23,
)
from gait_dynamics.trc_io import TRCFile

# Immutable asset SHA-256 hashes (must remain untouched by candidate)
IMMUTABLE_SHA256 = {
    "gait_dynamics/models/gait23_musculoskeletal.osim": "cd14075eadb38b5b4ec253a81d12269a12048c600f70af63648024284a9668c4",
    "gait_dynamics/models/cop_mlp_ar.pt": "75903f7e6b9fa0cc4056b72489daa4a02cabb7a8652fec5276c1a7dd657367c0",
    "gait_dynamics/multibody_rnea.py": "b64a1f3e49e1262441bfbbeb63bb7be679236e57ccc083f39053aabd77de0b51",
    "gait_dynamics/direct_collocation/muscle_model.py": "bde140b2974583a77c91d0983becf7ab31ed2a94667823b21033d4fe70cd5378",
}

# 15 internal rotational DOFs J_15 (excluding 6 pelvis DOFs and 2 unmeasured MTP DOFs)
INTERNAL_15_INDICES = [
    JOINT_INDEX[name]
    for name in (
        "hip_flexion_l",
        "hip_adduction_l",
        "hip_rotation_l",
        "hip_flexion_r",
        "hip_adduction_r",
        "hip_rotation_r",
        "knee_angle_l",
        "knee_angle_r",
        "ankle_angle_l",
        "ankle_angle_r",
        "subtalar_angle_l",
        "subtalar_angle_r",
        "lumbar_extension",
        "lumbar_bending",
        "lumbar_rotation",
    )
]

# Authoritative Dual-Lock Ceilings (CONTRACT.md Section 6.2)
POOLED_CEILINGS = {
    "vgrf_mae_bw": 3.36,
    "grf_3d_mae_bw": 2.0,
    "cop_2d_mae_cm": 1.9,
    "ik_rms_deg": 1.81,
    "moment_10dof_mae_bwht": 0.481,
    "kam_peak_err_bwht": 0.425,
    "pelvis_res_force_n": 3.0,
    "pelvis_res_moment_nm": 0.525,
    "jcf_mean_mae_bw": 0.3,
    "mcf_mae_bw": 0.224,
    "mcf_peak_err_bw": 0.33,
}

WORST_CASE_CEILINGS = {
    "mcf_peak_err_bw": 1.35,
    "kam_peak_err_bwht": 1.55,
    "vgrf_mae_bw": 6.1,
    "cop_2d_mae_cm": 3.35,
    "moment_10dof_mae_bwht": 0.74,
    "pelvis_res_force_n": 8.0,
    "pelvis_res_moment_nm": 3.2,
    "jcf_mean_mae_bw": 0.45,
    "mcf_mae_bw": 0.39,
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_immutable_assets(workspace_dir: str) -> Tuple[bool, List[str]]:
    errors = []
    for rel_path, expected_hash in IMMUTABLE_SHA256.items():
        full_path = os.path.join(workspace_dir, rel_path)
        if not os.path.isfile(full_path):
            errors.append(f"Missing immutable asset: {rel_path}")
            continue
        actual = sha256_file(full_path)
        if actual != expected_hash:
            errors.append(f"Modified immutable asset {rel_path}: sha256={actual[:12]} != {expected_hash[:12]}")
    return len(errors) == 0, errors


_EXPECTED_COP_STATE = None


def _get_expected_cop_state(orig_torch_load, rnea_mod):
    global _EXPECTED_COP_STATE
    if _EXPECTED_COP_STATE is None:
        ckpt = orig_torch_load(rnea_mod.default_cop_model_path(), map_location="cpu", weights_only=True)
        _EXPECTED_COP_STATE = {k: v.detach().cpu() for k, v in ckpt["state_dict"].items()}
    return _EXPECTED_COP_STATE


def check_critical_path_antibypass(trial_dir: str, out_path: str) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Verify every mandatory critical-path component genuinely executes on the trial."""
    import torch
    import gait_dynamics.cop_predictor as cop_mod
    import gait_dynamics.direct_collocation.muscle_model as mm_mod
    import gait_dynamics.foot_contact_optimizer as fco_mod
    import gait_dynamics.multibody_rnea as rnea_mod
    from gait_dynamics.pipeline import run_hybrid_dynamics_pipeline

    with open(os.path.join(trial_dir, "trial_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    M = int(meta["n_mesh"]) + 1

    counts = {
        "foot_opt_calls": 0,
        "mlp_ar_forward_calls": 0,
        "cop_ckpt_loaded": 0,
        "cop_weights_verified": 0,
        "rnea_model_inits": 0,
        "muscle_model_inits": 0,
        "casadi_nlp_calls": 0,
    }

    orig_fco_opt = fco_mod.FootPositionOptimizer.optimize
    orig_mlp_fwd = cop_mod.MLP_AR.forward
    orig_torch_load = torch.load
    orig_rnea_init = rnea_mod.MusculoskeletalModel23.__init__
    orig_mm_init = mm_mod.DeGrooteFregly2016MuscleModel.__init__
    orig_ca_nlpsol = ca.nlpsol
    orig_opti_solve = ca.Opti.solve
    expected_cop_sd = _get_expected_cop_state(orig_torch_load, rnea_mod)
    checked_weights_this_call = False

    def wrap_fco_opt(self, *a, **kw):
        counts["foot_opt_calls"] += 1
        return orig_fco_opt(self, *a, **kw)

    def wrap_mlp_fwd(self, *a, **kw):
        nonlocal checked_weights_this_call
        counts["mlp_ar_forward_calls"] += 1
        if not checked_weights_this_call:
            checked_weights_this_call = True
            sd = self.state_dict()
            if set(sd.keys()) == set(expected_cop_sd.keys()) and all(
                sd[k].shape == expected_cop_sd[k].shape and torch.equal(sd[k].detach().cpu(), expected_cop_sd[k])
                for k in expected_cop_sd
            ):
                counts["cop_weights_verified"] += 1
        return orig_mlp_fwd(self, *a, **kw)

    def wrap_torch_load(f, *a, **kw):
        if isinstance(f, (str, os.PathLike)) and os.path.basename(str(f)) == "cop_mlp_ar.pt":
            counts["cop_ckpt_loaded"] += 1
        return orig_torch_load(f, *a, **kw)

    def wrap_rnea_init(self, *a, **kw):
        counts["rnea_model_inits"] += 1
        return orig_rnea_init(self, *a, **kw)

    def wrap_mm_init(self, *a, **kw):
        counts["muscle_model_inits"] += 1
        return orig_mm_init(self, *a, **kw)

    def wrap_ca_nlpsol(*a, **kw):
        counts["casadi_nlp_calls"] += 1
        return orig_ca_nlpsol(*a, **kw)

    def wrap_opti_solve(self, *a, **kw):
        counts["casadi_nlp_calls"] += 1
        return orig_opti_solve(self, *a, **kw)

    fco_mod.FootPositionOptimizer.optimize = wrap_fco_opt
    cop_mod.MLP_AR.forward = wrap_mlp_fwd
    torch.load = wrap_torch_load
    rnea_mod.MusculoskeletalModel23.__init__ = wrap_rnea_init
    mm_mod.DeGrooteFregly2016MuscleModel.__init__ = wrap_mm_init
    ca.nlpsol = wrap_ca_nlpsol
    ca.Opti.solve = wrap_opti_solve

    errors = []
    api_ret = None
    try:
        api_ret = run_hybrid_dynamics_pipeline(trial_dir, out_path)
    except Exception as exc:
        errors.append(f"Pipeline raised exception during anti-bypass trace: {type(exc).__name__}: {exc}")
    finally:
        fco_mod.FootPositionOptimizer.optimize = orig_fco_opt
        cop_mod.MLP_AR.forward = orig_mlp_fwd
        torch.load = orig_torch_load
        rnea_mod.MusculoskeletalModel23.__init__ = orig_rnea_init
        mm_mod.DeGrooteFregly2016MuscleModel.__init__ = orig_mm_init
        ca.nlpsol = orig_ca_nlpsol
        ca.Opti.solve = orig_opti_solve

    if not errors:
        if not isinstance(api_ret, dict):
            errors.append(f"API must return dict[str, np.ndarray], got {type(api_ret).__name__}")
        elif os.path.isfile(out_path):
            saved = dict(np.load(out_path))
            if set(api_ret.keys()) != set(saved.keys()):
                errors.append(f"API returned keys differ from saved .npz: {set(api_ret.keys()) ^ set(saved.keys())}")
            else:
                for k in sorted(saved.keys()):
                    arr = np.asarray(api_ret[k])
                    if arr.shape != saved[k].shape or not np.allclose(arr, saved[k], rtol=0.0, atol=1e-12, equal_nan=True):
                        errors.append(f"API returned array differs from saved .npz for key '{k}'")
                        break

    if counts["foot_opt_calls"] < 1:
        errors.append("Bypass detected: FootPositionOptimizer.optimize was not executed")
    if counts["mlp_ar_forward_calls"] < 1 or counts["cop_weights_verified"] < 1:
        errors.append(
            f"Bypass detected: MLP_AR.forward ({counts['mlp_ar_forward_calls']}) with verified cop_mlp_ar.pt weights ({counts['cop_weights_verified']}) not executed"
        )
    if counts["rnea_model_inits"] < 1:
        errors.append("Bypass detected: MusculoskeletalModel23 was not instantiated")
    if counts["muscle_model_inits"] < 18 * M:
        errors.append(f"Bypass detected: DeGrooteFregly2016MuscleModel called {counts['muscle_model_inits']} < {18 * M} times")
    if counts["casadi_nlp_calls"] < 1:
        errors.append("Bypass detected: CasADi nonlinear optimization (nlpsol/Opti.solve) was not executed")

    return len(errors) == 0, counts, errors


def check_cli_and_determinism(
    trial_dir: str, api_npz_path: str, cli_npz_path: str, workspace_dir: str
) -> Tuple[bool, Dict[str, Any], List[str]]:
    errors = []
    env = os.environ.copy()
    env["PYTHONPATH"] = workspace_dir
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "gait_dynamics.pipeline", "--trial-dir", trial_dir, "--output", cli_npz_path],
            cwd=workspace_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, {"cli_sec": time.time() - t0}, ["CLI execution timed out (>120s)"]

    cli_sec = time.time() - t0
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout)[-400:]
        return False, {"cli_sec": cli_sec, "returncode": proc.returncode}, [f"CLI exited with code {proc.returncode}: {err_tail}"]

    if not os.path.isfile(cli_npz_path):
        return False, {"cli_sec": cli_sec}, ["CLI did not produce output .npz file"]

    d1 = dict(np.load(api_npz_path))
    d2 = dict(np.load(cli_npz_path))
    max_diff = 0.0
    if set(d1.keys()) != set(d2.keys()):
        errors.append(f"CLI vs API output keys differ: {set(d1.keys()) ^ set(d2.keys())}")
    else:
        for k in sorted(d1.keys()):
            if d1[k].shape != d2[k].shape:
                errors.append(f"Determinism shape mismatch for {k}: {d1[k].shape} vs {d2[k].shape}")
                continue
            diff = float(np.max(np.abs(d1[k] - d2[k])))
            max_diff = max(max_diff, diff)
            if not np.isfinite(diff) or diff > 1e-6:
                errors.append(f"Non-deterministic output for {k}: max_abs_diff={diff:.3e} > 1e-6")

    return len(errors) == 0, {"cli_sec": round(cli_sec, 3), "max_abs_diff": max_diff}, errors


def interior_swing_mask(fy_true: np.ndarray, erosion: int = 2) -> np.ndarray:
    """Strictly interior swing frames: Fy_true < 2.0 N eroded by +-erosion frames."""
    raw = np.asarray(fy_true, dtype=float) < 2.0
    M = len(raw)
    out = np.zeros(M, dtype=bool)
    for k in range(M):
        lo = max(0, k - erosion)
        hi = min(M, k + erosion + 1)
        if np.all(raw[lo:hi]):
            out[k] = True
    return out


def evaluate_regime(
    reg_info: Dict[str, Any],
    fixtures_dir: str,
    work_dir: str,
    precomputed_npz: str | None = None,
) -> Dict[str, Any]:
    """Run candidate pipeline freshly on a hidden regime and check all invariants & metrics."""
    reg_id = reg_info["id"]
    reg_dir = os.path.join(fixtures_dir, reg_id)
    trial_dir = os.path.join(reg_dir, "trial")
    gt_path = os.path.join(reg_dir, "gt.npz")
    out_npz = precomputed_npz or os.path.join(work_dir, f"{reg_id}_out.npz")

    with open(os.path.join(trial_dir, "trial_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    gt = dict(np.load(gt_path))

    t0 = time.time()
    inv_errors: List[str] = []
    sla_errors: List[str] = []
    metrics: Dict[str, float] = {}
    invariants: Dict[str, float] = {}

    if precomputed_npz is None or not os.path.isfile(precomputed_npz):
        _, _, trace_errors = check_critical_path_antibypass(trial_dir, out_npz)
        inv_errors.extend(trace_errors)

    runtime_sec = time.time() - t0
    if not os.path.isfile(out_npz):
        return {
            "id": reg_id,
            "family": reg_info["family"],
            "passed": False,
            "runtime_sec": round(runtime_sec, 3),
            "invariant_errors": inv_errors + ["Output .npz file was not written"],
            "sla_errors": [],
            "metrics": {},
            "invariants": {},
        }

    try:
        data = dict(np.load(out_npz))
    except Exception as exc:
        return {
            "id": reg_id,
            "family": reg_info["family"],
            "passed": False,
            "runtime_sec": round(runtime_sec, 3),
            "invariant_errors": [f"Failed to load output .npz: {exc}"],
            "sla_errors": [],
            "metrics": {},
            "invariants": {},
        }

    # --- Invariant 1: Grid & Schema Validity ---
    N = int(meta["n_mesh"])
    M = N + 1
    t_start, t_end = [float(x) for x in meta["time_window"]]
    t_expected = np.linspace(t_start, t_end, M)
    h = float(t_expected[1] - t_expected[0])

    trc_len = TRCFile(os.path.join(trial_dir, "markers.trc")).num_frames
    grf_len = len(load_grf_mot(os.path.join(trial_dir, "ml_grf.mot"))["time"])

    expected_shapes = {
        "time": (M,),
        "q": (23, M),
        "qd": (23, M),
        "qdd": (23, M),
        "grf_r": (3, M),
        "grf_l": (3, M),
        "cop_r": (3, M),
        "cop_l": (3, M),
        "joint_moments": (10, M),
        "pelvis_residual_force": (3, M),
        "pelvis_residual_moment": (3, M),
        "jcf_compressive": (3, M),
        "mcf_knee": (M,),
        "muscle_activations": (18, M),
        "refined_markers_y_offset": (trc_len,),
        "ml_cop_refined_x": (grf_len,),
    }
    for k, shp in expected_shapes.items():
        if k not in data:
            inv_errors.append(f"Missing output key: {k}")
        else:
            if data[k].shape != shp:
                inv_errors.append(f"Shape mismatch for {k}: {data[k].shape} != {shp}")
            if data[k].dtype != np.float64:
                inv_errors.append(f"Expected float64 for {k}, got {data[k].dtype}")
            elif not np.all(np.isfinite(data[k])):
                inv_errors.append(f"Non-finite values in {k}")

    if inv_errors:
        return {
            "id": reg_id,
            "family": reg_info["family"],
            "passed": False,
            "runtime_sec": round(runtime_sec, 3),
            "invariant_errors": inv_errors,
            "sla_errors": [],
            "metrics": {},
            "invariants": {},
        }

    time_err = float(np.max(np.abs(data["time"] - t_expected)))
    invariants["time_err_s"] = time_err
    # Compare entire trajectories across independent verification runs.
    fingerprint = hashlib.sha256()
    for key in sorted(expected_shapes):
        fingerprint.update(data[key].tobytes(order="C"))
    if time_err > 1e-6:
        inv_errors.append(f"Time grid mismatch: max_err={time_err:.3e} > 1e-6")

    # --- Invariant 2: Trapezoidal Kinematic Integration ---
    q = data["q"].astype(np.float64)
    qd = data["qd"].astype(np.float64)
    qdd = data["qdd"].astype(np.float64)
    q_int = float(np.max(np.abs(q[:, 1:] - q[:, :-1] - 0.5 * h * (qd[:, :-1] + qd[:, 1:]))))
    qd_int = float(np.max(np.abs(qd[:, 1:] - qd[:, :-1] - 0.5 * h * (qdd[:, :-1] + qdd[:, 1:]))))
    invariants["q_trap_err"] = q_int
    invariants["qd_trap_err"] = qd_int
    if q_int > 5.0e-3:
        inv_errors.append(f"Trapezoidal q defect {q_int:.4e} > 5e-3")
    if qd_int > 1.0e-1:
        inv_errors.append(f"Trapezoidal qd defect {qd_int:.4e} > 1e-1")

    # --- Invariant 3: Nominal Multibody & Contact Physics Realizability ---
    mass_kg = float(meta["subject_mass_kg"])
    height_m = float(meta["subject_height_m"])
    foot_scale = float(meta.get("foot_length_scale", 1.0))
    eval_leg = str(meta["eval_leg"]).lower()
    belt = meta["treadmill_belt_velocity_xz"] if meta.get("gait_style") == "treadmill" else (0.0, 0.0)
    v_belt_xz = tuple(map(float, belt))

    model = MusculoskeletalModel23(
        subject_mass_kg=mass_kg,
        subject_height_m=height_m,
        foot_length_scale=foot_scale,
    )
    dyn_phys = model.eval_dynamics_numpy(q, qd, qdd, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
    rxn_phys = dyn_phys["rxn_l"] if eval_leg == "l" else dyn_phys["rxn_r"]
    mom10_phys = model.extract_10dof_moments(dyn_phys["tau"], rxn_phys, eval_leg)

    grf_r_disc = float(np.max(np.abs(data["grf_r"] - dyn_phys["grf_r"])))
    grf_l_disc = float(np.max(np.abs(data["grf_l"] - dyn_phys["grf_l"])))
    res_f_disc = float(np.max(np.abs(data["pelvis_residual_force"] - dyn_phys["pelvis_residual_force"])))
    res_m_disc = float(np.max(np.abs(data["pelvis_residual_moment"] - dyn_phys["pelvis_residual_moment"])))
    mom_disc = float(np.max(np.abs(data["joint_moments"] - mom10_phys)))

    cop_disc_list = []
    for side in ("r", "l"):
        active = dyn_phys[f"grf_{side}"][1, :] > 25.0
        if np.any(active):
            c_rep = data[f"cop_{side}"][[0, 2], :][:, active]
            c_phy = dyn_phys[f"cop_{side}"][[0, 2], :][:, active]
            cop_disc_list.append(np.linalg.norm(c_rep - c_phy, axis=0) * 100.0)
    cop_disc_cm = float(np.mean(np.concatenate(cop_disc_list))) if cop_disc_list else 0.0

    invariants.update(
        {
            "grf_disc_n": max(grf_r_disc, grf_l_disc),
            "res_f_disc_n": res_f_disc,
            "res_m_disc_nm": res_m_disc,
            "mom_disc_nm": mom_disc,
            "cop_disc_cm": cop_disc_cm,
        }
    )
    if max(grf_r_disc, grf_l_disc) > 2.5:
        inv_errors.append(f"GRF physics realizability mismatch: {max(grf_r_disc, grf_l_disc):.2f} N > 2.5 N")
    if res_f_disc > 2.5:
        inv_errors.append(f"Pelvis residual force mismatch: {res_f_disc:.2f} N > 2.5 N")
    if res_m_disc > 1.2:
        inv_errors.append(f"Pelvis residual moment mismatch: {res_m_disc:.2f} Nm > 1.2 Nm")
    if mom_disc > 1.2:
        inv_errors.append(f"Joint moments physics mismatch: {mom_disc:.2f} Nm > 1.2 Nm")
    if cop_disc_cm > 0.8:
        inv_errors.append(f"COP physics realizability mismatch: {cop_disc_cm:.2f} cm > 0.8 cm")

    # --- Invariant 4: Anatomical & Non-Tunneling Bounds ---
    knee_min = float(min(np.min(q[JOINT_INDEX["knee_angle_l"], :]), np.min(q[JOINT_INDEX["knee_angle_r"], :])))
    foot_min_y = float(np.min(dyn_phys["foot_origins"][[1, 4, 7, 10], :]))
    invariants["knee_min_rad"] = knee_min
    invariants["foot_min_y_m"] = foot_min_y
    if knee_min < -0.05:
        inv_errors.append(f"Knee hyperextension violation: min_knee={knee_min:.4f} rad < -0.05")
    if foot_min_y < 0.0:
        inv_errors.append(f"Foot-floor tunneling violation: min_foot_y={foot_min_y:.4f} m < 0.0")

    # --- Invariant 5: Muscle Activation, Equilibrium & Loading Realizability ---
    acts = data["muscle_activations"].astype(np.float64)
    a_min, a_max = float(np.min(acts)), float(np.max(acts))
    invariants["act_min"] = a_min
    invariants["act_max"] = a_max
    if a_min < 0.009 or a_max > 1.001:
        inv_errors.append(f"Muscle activations out of bounds [0.009, 1.001]: [{a_min:.4f}, {a_max:.4f}]")

    jcf_phys, mcf_phys = model.compute_joint_contact_and_mcf(q, qd, rxn_phys, acts, eval_leg)
    jcf_disc = float(np.max(np.abs(data["jcf_compressive"] - jcf_phys)))
    mcf_disc = float(np.max(np.abs(data["mcf_knee"] - mcf_phys)))
    invariants["jcf_disc_n"] = jcf_disc
    invariants["mcf_disc_n"] = mcf_disc
    if jcf_disc > 2.5:
        inv_errors.append(f"JCF physics realizability mismatch: {jcf_disc:.2f} N > 2.5 N")
    if mcf_disc > 2.5:
        inv_errors.append(f"MCF physics realizability mismatch: {mcf_disc:.2f} N > 2.5 N")

    grf_true_eval = gt[f"grf_{eval_leg}"]
    cop_true_eval = gt[f"cop_{eval_leg}"]
    grf_phys_eval = dyn_phys[f"grf_{eval_leg}"]
    cop_phys_eval = dyn_phys[f"cop_{eval_leg}"]

    stance_mask = grf_true_eval[1, :] > 25.0
    dof6 = [JOINT_INDEX[f"{d}_{eval_leg}"] for d in LOWER_LIMB_DOFS_6]
    eq_res = []
    for k in np.where(stance_mask)[0]:
        g_k = model.get_lower_limb_muscle_geometry(q[:, k], qd[:, k], eval_leg)
        fm_k = acts[:, k] * g_k["f_act_cap"] + g_k["f_pas"]
        eq_res.append(g_k["moment_arms"] @ fm_k - dyn_phys["tau"][dof6, k])
    musc_eq_rms = float(np.sqrt(np.mean(np.square(eq_res)))) if eq_res else 0.0
    invariants["musc_eq_stance_rms_nm"] = musc_eq_rms
    if musc_eq_rms > 8.0:
        inv_errors.append(f"Muscle static equilibrium RMS in stance {musc_eq_rms:.2f} Nm > 8.0 Nm")

    # --- Invariant 6: Swing-Phase Ghost Force Suppression ---
    sw_mask = interior_swing_mask(grf_true_eval[1, :], erosion=2)
    swing_ghost_fy = float(np.mean(grf_phys_eval[1, sw_mask])) if np.any(sw_mask) else 0.0
    invariants["swing_ghost_fy_n"] = swing_ghost_fy
    if swing_ghost_fy > 35.0:
        inv_errors.append(f"Swing-phase ghost vertical GRF {swing_ghost_fy:.2f} N > 35.0 N")

    # --- Quantitative Metrics (CONTRACT.md Section 6.1, strictly on verified physical outputs) ---
    bw = model.bw_N
    bwht = bw * height_m
    cop_mask = grf_true_eval[1, :] > (0.15 * bw)
    if not np.any(cop_mask):
        st_idx = np.where(stance_mask)[0]
        cop_mask = np.zeros(M, dtype=bool)
        if len(st_idx) > 2:
            cop_mask[st_idx[1:-1]] = True
        else:
            cop_mask = stance_mask

    metrics = {
        "vgrf_mae_bw": float(100.0 * np.mean(np.abs(grf_phys_eval[1, stance_mask] - grf_true_eval[1, stance_mask])) / bw),
        "grf_3d_mae_bw": float(100.0 * np.mean(np.abs(grf_phys_eval[:, stance_mask] - grf_true_eval[:, stance_mask])) / bw),
        "cop_2d_mae_cm": float(100.0 * np.mean(np.linalg.norm(cop_phys_eval[[0, 2], :][:, cop_mask] - cop_true_eval[[0, 2], :][:, cop_mask], axis=0))),
        "ik_rms_deg": float(np.rad2deg(np.sqrt(np.mean((q[INTERNAL_15_INDICES, :] - gt["q"][INTERNAL_15_INDICES, :]) ** 2)))),
        "moment_10dof_mae_bwht": float(100.0 * np.mean(np.abs(mom10_phys[:, stance_mask] - gt["joint_moments"][:, stance_mask])) / bwht),
        "kam_peak_err_bwht": float(100.0 * abs(float(np.max(mom10_phys[3, stance_mask])) - float(np.max(gt["joint_moments"][3, stance_mask]))) / bwht),
        "pelvis_res_force_n": float(np.mean(np.linalg.norm(dyn_phys["pelvis_residual_force"][:, stance_mask], axis=0))),
        "pelvis_res_moment_nm": float(np.mean(np.linalg.norm(dyn_phys["pelvis_residual_moment"][:, stance_mask], axis=0))),
        "jcf_mean_mae_bw": float(np.mean(np.abs(jcf_phys[:, stance_mask] - gt["jcf_compressive"][:, stance_mask])) / bw),
        "mcf_mae_bw": float(np.mean(np.abs(mcf_phys[stance_mask] - gt["mcf_knee"][stance_mask])) / bw),
        "mcf_peak_err_bw": float(abs(float(np.max(mcf_phys[stance_mask])) - float(np.max(gt["mcf_knee"][stance_mask]))) / bw),
    }

    for m_key, ceil in WORST_CASE_CEILINGS.items():
        if metrics[m_key] > ceil:
            sla_errors.append(f"Per-regime worst-case {m_key}={metrics[m_key]:.4f} > {ceil}")

    passed = (len(inv_errors) == 0) and (len(sla_errors) == 0)
    return {
        "id": reg_id,
        "family": reg_info["family"],
        "passed": passed,
        "trajectory_sha256": fingerprint.hexdigest(),
        "runtime_sec": round(runtime_sec, 3),
        "invariant_errors": inv_errors,
        "sla_errors": sla_errors,
        "metrics": {k: round(v, 5) for k, v in metrics.items()},
        "invariants": {k: round(v, 6) for k, v in invariants.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Role B independent hidden verifier.")
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--results", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    t_suite = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.reward)), exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)

    with open(os.path.join(args.fixtures, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    regimes = manifest["regimes"]

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, case_dict: Dict[str, Any]):
        cases.append(case_dict)
        if family not in families:
            families[family] = {"total": 0, "pass": 0, "fail": 0}
        families[family]["total"] += 1
        if case_dict["passed"]:
            families[family]["pass"] += 1
        else:
            families[family]["fail"] += 1

    # --- Family 7: Integrity, Anti-Bypass, CLI & Determinism ---
    ok_sha, sha_errs = check_immutable_assets(args.workspace)
    record_case(
        "F7_integrity_antibypass_resources",
        {
            "id": "check_immutable_assets_sha256",
            "family": "F7_integrity_antibypass_resources",
            "passed": ok_sha,
            "errors": sha_errs,
        },
    )

    first_reg = regimes[0]
    first_trial_dir = os.path.join(args.fixtures, first_reg["id"], "trial")
    first_api_npz = os.path.join(args.work_dir, f"{first_reg['id']}_out.npz")
    first_cli_npz = os.path.join(args.work_dir, f"{first_reg['id']}_cli.npz")

    # Use the two allotted CPUs for independent trials. Spawn a fresh
    # interpreter to isolate native solver state. Keep output paths unique
    # and reduce scores in manifest order regardless of completion order.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        pending = {
            i: worker.submit(evaluate_regime, regimes[i], args.fixtures, args.work_dir)
            for i in range(1, len(regimes), 2)
        }
        ok_ab, ab_counts, ab_errs = check_critical_path_antibypass(first_trial_dir, first_api_npz)
        record_case(
            "F7_integrity_antibypass_resources",
            {
                "id": "check_critical_path_antibypass",
                "family": "F7_integrity_antibypass_resources",
                "passed": ok_ab,
                "call_counts": ab_counts,
                "errors": ab_errs,
            },
        )

        if os.path.isfile(first_api_npz):
            ok_cli, cli_info, cli_errs = check_cli_and_determinism(
                first_trial_dir, first_api_npz, first_cli_npz, args.workspace
            )
        else:
            ok_cli, cli_info, cli_errs = False, {}, ["Skipped CLI determinism check because first API run produced no output"]
        record_case(
            "F7_integrity_antibypass_resources",
            {
                "id": "check_cli_and_determinism",
                "family": "F7_integrity_antibypass_resources",
                "passed": ok_cli,
                "details": cli_info,
                "errors": cli_errs,
            },
        )

        # Families 1..6. Reuse the instrumented API output on trial zero.
        regime_results = []
        for idx, reg_info in enumerate(regimes):
            if idx in pending:
                res = pending[idx].result()
            else:
                res = evaluate_regime(reg_info, args.fixtures, args.work_dir,
                                      precomputed_npz=first_api_npz if idx == 0 else None)
            regime_results.append(res)

    for idx, (reg_info, res) in enumerate(zip(regimes, regime_results)):
        record_case(reg_info["family"], res)
        status_str = "PASS" if res["passed"] else "FAIL"
        m = res.get("metrics", {})
        if m:
            print(
                f"[{idx+1:2d}/16] {res['id']:28s} {status_str} ({res['runtime_sec']:4.1f}s) | "
                f"vGRF={m['vgrf_mae_bw']:.2f}% COP={m['cop_2d_mae_cm']:.2f}cm IK={m['ik_rms_deg']:.2f}d "
                f"M10={m['moment_10dof_mae_bwht']:.3f}% resF={m['pelvis_res_force_n']:.2f}N "
                f"resM={m['pelvis_res_moment_nm']:.2f}Nm JCF={m['jcf_mean_mae_bw']:.3f} MCF={m['mcf_mae_bw']:.3f}",
                flush=True,
            )
        else:
            print(
                f"[{idx+1:2d}/16] {res['id']:28s} {status_str} ({res['runtime_sec']:4.1f}s) | {res['invariant_errors']}",
                flush=True,
            )

    # --- Family 8: Pooled Quantitative Dual-Lock SLAs across all 16 regimes ---
    pooled_metrics: Dict[str, float] = {}
    worst_metrics: Dict[str, float] = {}
    valid_metric_regs = [r for r in regime_results if r.get("metrics")]
    if len(valid_metric_regs) == len(regimes):
        for k in POOLED_CEILINGS:
            vals = [float(r["metrics"][k]) for r in valid_metric_regs]
            pooled_metrics[k] = round(float(np.mean(vals)), 5)
            worst_metrics[k] = round(float(np.max(vals)), 5)

    for k, ceil in POOLED_CEILINGS.items():
        if k in pooled_metrics:
            val = pooled_metrics[k]
            ok_m = val <= ceil
            err = [] if ok_m else [f"Pooled mean {k}={val:.5f} > {ceil}"]
        else:
            val = float("nan")
            ok_m = False
            err = [f"Pooled mean {k} unavailable (only {len(valid_metric_regs)}/{len(regimes)} regimes produced metrics)"]
        record_case(
            "F8_pooled_quantitative_slas",
            {
                "id": f"pooled_{k}",
                "family": "F8_pooled_quantitative_slas",
                "passed": ok_m,
                "value": None if np.isnan(val) else val,
                "ceiling": ceil,
                "errors": err,
            },
        )

    # --- Resource budget check (<= 3.0 GiB RSS) ---
    rss_self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss_gib = float(max(rss_self_kb, rss_child_kb)) / (1024.0 * 1024.0)
    ok_mem = peak_rss_gib <= 3.0
    record_case(
        "F7_integrity_antibypass_resources",
        {
            "id": "check_peak_memory_budget",
            "family": "F7_integrity_antibypass_resources",
            "passed": ok_mem,
            "peak_rss_gib": round(peak_rss_gib, 4),
            "limit_gib": 3.0,
            "errors": [] if ok_mem else [f"Peak RSS {peak_rss_gib:.3f} GiB > 3.0 GiB"],
        },
    )

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if n_fail == 0 else 0.0
    runtime_total = round(time.time() - t_suite, 3)

    summary = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "runtime_sec": runtime_total,
        "peak_rss_gib": round(peak_rss_gib, 4),
        "pooled_metrics": pooled_metrics,
        "worst_case_metrics": worst_metrics,
        "pooled_ceilings": POOLED_CEILINGS,
        "worst_case_ceilings": WORST_CASE_CEILINGS,
        "families": families,
        "cases": cases,
    }

    with open(args.results, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with open(args.reward, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"\nVERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f} "
        f"runtime={runtime_total:.1f}s peak_rss={peak_rss_gib:.3f}GiB",
        flush=True,
    )
    if pooled_metrics:
        print("POOLED MEANS vs CEILINGS:", flush=True)
        for k, ceil in POOLED_CEILINGS.items():
            v = pooled_metrics[k]
            w = worst_metrics[k]
            w_ceil = WORST_CASE_CEILINGS.get(k)
            w_str = f" (worst={w:.4f}/{w_ceil})" if w_ceil is not None else f" (worst={w:.4f})"
            headroom = (ceil - v) / ceil * 100.0
            print(f"  {k:24s}: {v:8.4f} <= {ceil:6.3f} (headroom {headroom:+5.1f}%){w_str}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
