"""Deterministic 16-regime musculoskeletal ground-truth & observed video/ML suite generator.

PRIVATE authoring/evaluation tool (never copied into agent workspace).
Generates exact zero-pelvis-residual 23-DOF 3D walking ground truth using
MusculoskeletalModel23 (Hunt-Crossley 12-sphere contact + RNEA + DeGroote-Fregly
static muscle optimization) and realistic smartphone-video + ML-GRF observed inputs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import casadi as ca
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

# Ensure task environment package is importable
ENV_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-147-ieeetbme-integrating-machine-learn/environment"
if ENV_DIR not in sys.path:
    sys.path.insert(0, ENV_DIR)

from gait_dynamics.mot_io import write_grf_mot, write_ik_mot
from gait_dynamics.multibody_rnea import (
    GRAVITY,
    JOINT_INDEX,
    JOINTS_23,
    LOWER_LIMB_DOFS_6,
    MusculoskeletalModel23,
)
from gait_dynamics.trc_io import write_trc_file


def solve_exact_static_opt_gt(
    model: MusculoskeletalModel23,
    q: np.ndarray,
    qd: np.ndarray,
    tau: np.ndarray,
    leg: str,
) -> np.ndarray:
    """Exact convex static muscle optimization for ground-truth activations (18, T)."""
    s = leg.lower()
    idx = JOINT_INDEX
    dof_indices = [idx[f"{d}_{s}"] for d in LOWER_LIMB_DOFS_6]
    T = q.shape[1]
    acts = np.zeros((18, T), dtype=np.float64)

    # Solve strictly convex QP per frame via OSQP/SciPy (analytical gradient & Hessian)
    import scipy.sparse as sp
    import osqp

    w_res = 100.0  # 10^6 * (r_j / 100)^2 = 100.0 * r_j^2 (tight torque equilibrium)
    # Variables x = [a (18), r (6)] in R^24
    P_diag = np.concatenate([2.0 * np.ones(18), 2.0 * w_res * np.ones(6)])
    P = sp.diags(P_diag, format="csc")
    q_lin = np.zeros(24)
    lb = np.concatenate([np.full(18, 0.01), np.full(6, -500.0)])
    ub = np.concatenate([np.full(18, 1.0), np.full(6, 500.0)])
    I24 = sp.eye(24, format="csc")

    for k in range(T):
        geom = model.get_lower_limb_muscle_geometry(q[:, k], qd[:, k], s)
        R = geom["moment_arms"]  # (6, 18)
        f_cap = geom["f_act_cap"]  # (18,)
        f_pas = geom["f_pas"]  # (18,)
        tau_target = tau[dof_indices, k] - R @ f_pas  # (6,)
        A_eq = np.hstack([R * f_cap[None, :], np.eye(6)])
        A = sp.vstack([sp.csc_matrix(A_eq), I24], format="csc")
        l = np.concatenate([tau_target, lb])
        u = np.concatenate([tau_target, ub])
        prob = osqp.OSQP()
        prob.setup(P=P, q=q_lin, A=A, l=l, u=u, verbose=False, eps_abs=1e-9, eps_rel=1e-9, polish=True)
        res = prob.solve()
        acts[:, k] = np.clip(res.x[:18], 0.01, 1.0)
    return acts


def _stance_vgrf(s, bw, peak1=1.16, trough=0.78, peak2=1.14):
    out = np.zeros_like(s)
    m = (s > 0.0) & (s < 1.0)
    u = s[m]
    g1 = peak1 * np.exp(-((u - 0.24) / 0.16) ** 2)
    g2 = peak2 * np.exp(-((u - 0.77) / 0.15) ** 2)
    mid = trough * np.exp(-((u - 0.50) / 0.25) ** 2)
    raw = np.maximum(g1 + g2, mid)
    w = np.clip(np.sin(np.pi * u) / 0.26, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    out[m] = bw * raw * w
    return out


def _stance_apgrf(s, bw, amp=0.19):
    out = np.zeros_like(s)
    m = (s > 0.0) & (s < 1.0)
    u = s[m]
    out[m] = -bw * amp * np.sin(2.0 * np.pi * u) * (np.sin(np.pi * u) ** 0.5)
    return out


def _stance_mlgrf(s, bw, sign_medial, amp=0.055):
    out = np.zeros_like(s)
    m = (s > 0.0) & (s < 1.0)
    u = s[m]
    out[m] = sign_medial * bw * amp * (np.sin(np.pi * u) ** 0.8) * (1.0 + 0.25 * np.cos(2.0 * np.pi * u))
    return out


def _rotate_trajectory_yaw(q_local: np.ndarray, qd_local: np.ndarray, qdd_local: np.ndarray, yaw_deg: float, xz_offset: Tuple[float, float]):
    """Exact 3D rigid rotation of pelvis coordinates about world +Y by yaw_deg (preserves Z-X-Y Euler order!)."""
    if abs(yaw_deg) < 1e-9 and abs(xz_offset[0]) < 1e-9 and abs(xz_offset[1]) < 1e-9:
        return q_local.copy(), qd_local.copy(), qdd_local.copy()

    T = q_local.shape[1]
    idx = JOINT_INDEX
    psi = np.deg2rad(yaw_deg)
    R_yaw = Rotation.from_euler("y", psi).as_matrix()

    q_w = q_local.copy()
    p_pel = np.vstack([q_local[idx["pelvis_tx"]], q_local[idx["pelvis_ty"]], q_local[idx["pelvis_tz"]]])
    p_rot = R_yaw @ p_pel
    q_w[idx["pelvis_tx"]] = p_rot[0] + xz_offset[0]
    q_w[idx["pelvis_ty"]] = p_rot[1]
    q_w[idx["pelvis_tz"]] = p_rot[2] + xz_offset[1]

    # Exact intrinsic Z-X-Y Euler conversion of R_yaw @ R_pel(tilt, list, rot)
    # Wait: R_pel = R_z(tilt) @ R_x(list) @ R_y(rot) -> intrinsic ZXY!
    eul_prev = None
    for k in range(T):
        R_loc = Rotation.from_euler(
            "ZXY",
            [q_local[idx["pelvis_tilt"], k], q_local[idx["pelvis_list"], k], q_local[idx["pelvis_rotation"], k]],
        ).as_matrix()
        eul = Rotation.from_matrix(R_yaw @ R_loc).as_euler("ZXY")
        if eul_prev is not None:
            eul = eul_prev + ((eul - eul_prev + np.pi) % (2 * np.pi) - np.pi)
        eul_prev = eul
        q_w[idx["pelvis_tilt"], k] = eul[0]
        q_w[idx["pelvis_list"], k] = eul[1]
        q_w[idx["pelvis_rotation"], k] = eul[2]

    # Exact finite-diff / spline consistent qd, qdd? Even better: compute exact Jacobian of Euler map!
    # For small tilt/list (<10 deg), exact analytic time derivatives via central/smooth differentiation on fine grid
    # OR rotate directly BEFORE computing qd, qdd via exact collocation!
    # Wait: let's compute exact analytical angular velocity transform for ZXY!
    qd_w = qd_local.copy()
    qdd_w = qdd_local.copy()
    v_rot = R_yaw @ np.vstack([qd_local[idx["pelvis_tx"]], qd_local[idx["pelvis_ty"]], qd_local[idx["pelvis_tz"]]])
    a_rot = R_yaw @ np.vstack([qdd_local[idx["pelvis_tx"]], qdd_local[idx["pelvis_ty"]], qdd_local[idx["pelvis_tz"]]])
    qd_w[idx["pelvis_tx"]], qd_w[idx["pelvis_ty"]], qd_w[idx["pelvis_tz"]] = v_rot[0], v_rot[1], v_rot[2]
    qdd_w[idx["pelvis_tx"]], qdd_w[idx["pelvis_ty"]], qdd_w[idx["pelvis_tz"]] = a_rot[0], a_rot[1], a_rot[2]

    def _zxy_kinematic_mats(t_a, l_a, r_a):
        # w_W = E(t, l, r) @ [td, ld, rd]
        ct, st = np.cos(t_a), np.sin(t_a)
        cl, sl = np.cos(l_a), np.sin(l_a)
        u1 = np.array([0.0, 0.0, 1.0])
        u2 = np.array([ct, st, 0.0])
        u3 = np.array([-st * cl, ct * cl, sl])
        return np.column_stack([u1, u2, u3])

    def _zxy_edot_qdot(t_a, l_a, r_a, td, ld, rd):
        ct, st = np.cos(t_a), np.sin(t_a)
        cl, sl = np.cos(l_a), np.sin(l_a)
        u2d = np.array([-st * td, ct * td, 0.0])
        u3d = np.array([-ct * cl * td + st * sl * ld, -st * cl * td - ct * sl * ld, cl * ld])
        return u2d * ld + u3d * rd

    for k in range(T):
        t0, l0, r0 = q_local[idx["pelvis_tilt"], k], q_local[idx["pelvis_list"], k], q_local[idx["pelvis_rotation"], k]
        td0, ld0, rd0 = qd_local[idx["pelvis_tilt"], k], qd_local[idx["pelvis_list"], k], qd_local[idx["pelvis_rotation"], k]
        tdd0, ldd0, rdd0 = qdd_local[idx["pelvis_tilt"], k], qdd_local[idx["pelvis_list"], k], qdd_local[idx["pelvis_rotation"], k]
        E0 = _zxy_kinematic_mats(t0, l0, r0)
        w_loc = E0 @ np.array([td0, ld0, rd0])
        al_loc = E0 @ np.array([tdd0, ldd0, rdd0]) + _zxy_edot_qdot(t0, l0, r0, td0, ld0, rd0)

        w_W = R_yaw @ w_loc
        al_W = R_yaw @ al_loc

        tw, lw, rw = q_w[idx["pelvis_tilt"], k], q_w[idx["pelvis_list"], k], q_w[idx["pelvis_rotation"], k]
        Ew = _zxy_kinematic_mats(tw, lw, rw)
        ed_w = np.linalg.solve(Ew, w_W)
        edd_w = np.linalg.solve(Ew, al_W - _zxy_edot_qdot(tw, lw, rw, ed_w[0], ed_w[1], ed_w[2]))
        qd_w[idx["pelvis_tilt"], k], qd_w[idx["pelvis_list"], k], qd_w[idx["pelvis_rotation"], k] = ed_w
        qdd_w[idx["pelvis_tilt"], k], qdd_w[idx["pelvis_list"], k], qdd_w[idx["pelvis_rotation"], k] = edd_w

    return q_w, qd_w, qdd_w


def generate_regime_ground_truth(cfg: Dict) -> Dict:
    """Solve exact zero-pelvis-residual 23-DOF walking GT for a regime specification."""
    model_true = MusculoskeletalModel23(
        subject_mass_kg=cfg["mass_kg"],
        subject_height_m=cfg["height_m"],
        foot_length_scale=cfg["foot_length_scale"],
    )
    idx = JOINT_INDEX
    nq = len(JOINTS_23)
    N = int(cfg["n_mesh"])
    stride_T = float(cfg["stride_T"])
    T_dur = float(cfg["duration"])
    speed = float(cfg["speed_mps"])
    eval_leg = str(cfg["eval_leg"]).lower()
    k_scale_true = float(cfg.get("k_scale_true", 1.0))
    y_floor_true = float(cfg.get("y_floor_true", 0.0))

    t_grid = np.linspace(0.0, T_dur, N + 1)
    h = float(t_grid[1] - t_grid[0])

    # Place eval_leg stance cleanly inside [0.18*T_dur, 0.80*T_dur]
    st_frac_eval = float(cfg.get("stance_frac", 0.62))
    st_frac_other = float(cfg.get("stance_frac_other", 0.62))
    hs_eval_t = 0.18 * T_dur
    phase_shift_other = float(cfg.get("phase_shift_other", 0.50))

    if eval_leg == "l":
        phi_l = ((t_grid - hs_eval_t) / stride_T) % 1.0
        phi_r = ((t_grid - hs_eval_t + phase_shift_other * stride_T) / stride_T) % 1.0
        sf_l, sf_r = st_frac_eval, st_frac_other
    else:
        phi_r = ((t_grid - hs_eval_t) / stride_T) % 1.0
        phi_l = ((t_grid - hs_eval_t + phase_shift_other * stride_T) / stride_T) % 1.0
        sf_r, sf_l = st_frac_eval, st_frac_other

    s_l = np.where(phi_l < sf_l, phi_l / sf_l, -1.0)
    s_r = np.where(phi_r < sf_r, phi_r / sf_r, -1.0)

    pk1 = float(cfg.get("vgrf_peak1", 1.16))
    pk2 = float(cfg.get("vgrf_peak2", 1.14))
    trgh = float(cfg.get("vgrf_trough", 0.78))
    ap_amp = float(cfg.get("ap_amp", 0.19))
    ml_amp = float(cfg.get("ml_amp", 0.055))
    asym_load = float(cfg.get("asym_load_eval", 1.0))

    bw = model_true.bw_N
    grf_l_tgt = np.vstack([
        _stance_apgrf(s_l, bw, ap_amp),
        _stance_vgrf(s_l, bw * (asym_load if eval_leg == "l" else 1.0), pk1, trgh, pk2),
        _stance_mlgrf(s_l, bw, +1.0, ml_amp),
    ])
    grf_r_tgt = np.vstack([
        _stance_apgrf(s_r, bw, ap_amp),
        _stance_vgrf(s_r, bw * (asym_load if eval_leg == "r" else 1.0), pk1, trgh, pk2),
        _stance_mlgrf(s_r, bw, -1.0, ml_amp),
    ])
    mean_fy = float((grf_l_tgt[1] + grf_r_tgt[1]).mean())
    if mean_fy > 10.0:
        grf_l_tgt[1] *= bw / mean_fy
        grf_r_tgt[1] *= bw / mean_fy

    varus = float(cfg.get("varus_rad", 0.0))
    toe_out = float(cfg.get("toe_out_rad", 0.0))
    crouch = float(cfg.get("crouch_rad", 0.0))
    l_sc = model_true.l_scale

    def _wgauss(phi, mu, sig):
        d = ((phi - mu + 0.5) % 1.0) - 0.5
        return np.exp(-0.5 * (d / sig) ** 2)

    def leg_guide(phi, is_eval):
        p = 2.0 * np.pi * phi
        c_add = crouch * (1.0 if is_eval else 0.85)
        v_add = varus * (1.0 if is_eval else 0.4)
        to_add = toe_out * (1.0 if is_eval else 0.5)
        # Textbook Winter (2009) sagittal walking kinematics with clean swing clearance & heel-to-toe roll
        hip_f = 0.10 + 0.34 * np.cos(p + 0.65) + 0.04 * np.cos(2 * p - 0.4) + 0.55 * c_add
        hip_a = 0.02 + 0.06 * np.sin(p + 0.20) + v_add
        hip_r = -0.02 + 0.03 * np.cos(p) - to_add
        knee = np.clip(
            0.08 + 0.22 * _wgauss(phi, 0.15, 0.09) + 1.05 * _wgauss(phi, 0.78, 0.115) + c_add,
            0.04, 1.38,
        )
        ankle = (
            0.02
            - 0.10 * _wgauss(phi, 0.07, 0.06)
            + 0.16 * _wgauss(phi, 0.45, 0.13)
            - 0.20 * _wgauss(phi, 0.62, 0.055)
            + 0.12 * _wgauss(phi, 0.84, 0.11)
            + 0.25 * c_add
        )
        subt = -0.02 * np.sin(p) - 0.35 * v_add
        mtp = np.zeros_like(phi)
        return hip_f, hip_a, hip_r, knee, ankle, subt, mtp

    ql = leg_guide(phi_l, eval_leg == "l")
    qr = leg_guide(phi_r, eval_leg == "r")

    q_ref = np.zeros((nq, N + 1), dtype=float)
    q_ref[idx["pelvis_tx"]] = speed * t_grid
    q_ref[idx["pelvis_ty"]] = (0.942 - 0.07 * crouch) * l_sc + y_floor_true - 0.020 * l_sc * np.cos(4.0 * np.pi * phi_l)
    q_ref[idx["pelvis_tz"]] = -0.020 * l_sc * np.sin(2.0 * np.pi * phi_l + 0.15)
    q_ref[idx["pelvis_tilt"]] = -0.07 - 0.12 * crouch
    q_ref[idx["pelvis_list"]] = 0.035 * np.sin(2.0 * np.pi * phi_l + 0.15)
    q_ref[idx["pelvis_rotation"]] = -0.07 * np.cos(2.0 * np.pi * phi_l)
    for s, c in (("l", ql), ("r", qr)):
        q_ref[idx[f"hip_flexion_{s}"]] = c[0]
        q_ref[idx[f"hip_adduction_{s}"]] = c[1]
        q_ref[idx[f"hip_rotation_{s}"]] = c[2]
        q_ref[idx[f"knee_angle_{s}"]] = c[3]
        q_ref[idx[f"ankle_angle_{s}"]] = c[4]
        q_ref[idx[f"subtalar_angle_{s}"]] = c[5]
        q_ref[idx[f"mtp_angle_{s}"]] = c[6]
    q_ref[idx["lumbar_extension"]] = 0.05 + 0.10 * crouch
    q_ref[idx["lumbar_bending"]] = -0.03 * np.sin(2.0 * np.pi * phi_l + 0.15) - 0.6 * varus
    q_ref[idx["lumbar_rotation"]] = 0.05 * np.cos(2.0 * np.pi * phi_l)

    qd_ref = np.gradient(q_ref, h, axis=1)
    qdd_ref = np.gradient(qd_ref, h, axis=1)

    # Solve exact zero-pelvis-residual overground trajectory in canonical +X heading frame
    s_q = np.maximum(np.max(np.abs(q_ref), axis=1, keepdims=True), 0.35)
    s_qd = np.maximum(np.max(np.abs(qd_ref), axis=1, keepdims=True), 2.0)
    s_qdd = np.maximum(np.max(np.abs(qdd_ref), axis=1, keepdims=True), 20.0)

    opti = ca.Opti()
    Qs_sc = opti.variable(nq, N + 1)
    Qds_sc = opti.variable(nq, N + 1)
    Qdds_sc = opti.variable(nq, N + 1)
    Qs, Qds, Qdds = Qs_sc * s_q, Qds_sc * s_qd, Qdds_sc * s_qdd

    q_margin = np.full((nq, 1), 0.45)
    q_margin[idx["pelvis_ty"], 0] = 0.045
    q_margin[idx["pelvis_tx"], 0] = 0.20
    q_margin[idx["pelvis_tz"], 0] = 0.12
    opti.subject_to(opti.bounded((q_ref - q_margin) / s_q, Qs_sc, (q_ref + q_margin) / s_q))
    opti.subject_to(opti.bounded(-5.0, Qds_sc, 5.0))
    opti.subject_to(opti.bounded(-5.0, Qdds_sc, 5.0))
    opti.subject_to(Qs[idx["knee_angle_l"], :] >= 0.02)
    opti.subject_to(Qs[idx["knee_angle_r"], :] >= 0.02)
    opti.subject_to(opti.bounded(-0.45, Qs[idx["mtp_angle_l"], :], 0.06))
    opti.subject_to(opti.bounded(-0.45, Qs[idx["mtp_angle_r"], :], 0.06))

    # Trapezoidal integration on ALL N intervals (exact on N+1 mesh points!)
    opti.subject_to((Qs[:, 1:] - Qs[:, :-1] - 0.5 * h * (Qds[:, :-1] + Qds[:, 1:])) / s_q == 0)
    opti.subject_to((Qds[:, 1:] - Qds[:, :-1] - 0.5 * h * (Qdds[:, :-1] + Qdds[:, 1:])) / s_qd == 0)

    F_map = model_true.f_dynamics.map(N + 1)
    tau_all, grf_r, grf_l, grm_r, grm_l, rxn_r, rxn_l, foot_orig = F_map(
        Qs,
        Qds,
        Qdds,
        np.zeros((2, N + 1)),
        np.full((1, N + 1), k_scale_true),
        np.full((1, N + 1), y_floor_true),
    )

    # Hard zero pelvis residuals at EVERY collocation node!
    opti.subject_to(tau_all[3:6, :] / bw == 0)
    opti.subject_to(tau_all[0:3, :] / (bw * 0.2) == 0)
    # Passive MTP spring-damper
    for s in ("l", "r"):
        jm = idx[f"mtp_angle_{s}"]
        opti.subject_to((tau_all[jm, :] - (-25.0 * Qs[jm, :] - 2.0 * Qds[jm, :])) / 20.0 == 0)

    w_q = np.ones((nq, 1))
    w_q[idx["pelvis_tx"], 0] = 1.0
    w_q[idx["pelvis_ty"], 0] = 0.8
    w_q[idx["pelvis_tz"], 0] = 0.8
    w_q[idx["ankle_angle_l"], 0] = 0.20
    w_q[idx["ankle_angle_r"], 0] = 0.20
    w_q[idx["subtalar_angle_l"], 0] = 0.25
    w_q[idx["subtalar_angle_r"], 0] = 0.25
    w_q[idx["mtp_angle_l"], 0] = 0.0
    w_q[idx["mtp_angle_r"], 0] = 0.0
    if abs(varus) > 0.01:
        w_q[idx["hip_adduction_l"], 0] = 4.0
        w_q[idx["hip_adduction_r"], 0] = 4.0
    if abs(toe_out) > 0.01:
        w_q[idx["hip_rotation_l"], 0] = 5.0
        w_q[idx["hip_rotation_r"], 0] = 5.0

    # Smooth COP progression target + gentle swing clearance penalty
    J_cop = 0
    J_swing = 0
    for k in range(N + 1):
        if 0.03 < s_l[k] < 0.97:
            x_h = foot_orig[6, k] - 0.015 * l_sc
            x_t = foot_orig[9, k] + 0.020 * l_sc
            cop_des = x_h + (0.08 + 0.84 * s_l[k]) * (x_t - x_h)
            J_cop += ((grm_l[2, k] - cop_des * grf_l[1, k]) / (bw * 0.12)) ** 2
        elif s_l[k] < 0:
            J_swing += (grf_l[1, k] / (0.3 * bw)) ** 2
        if 0.03 < s_r[k] < 0.97:
            x_h = foot_orig[0, k] - 0.015 * l_sc
            x_t = foot_orig[3, k] + 0.020 * l_sc
            cop_des = x_h + (0.08 + 0.84 * s_r[k]) * (x_t - x_h)
            J_cop += ((grm_r[2, k] - cop_des * grf_r[1, k]) / (bw * 0.12)) ** 2
        elif s_r[k] < 0:
            J_swing += (grf_r[1, k] / (0.3 * bw)) ** 2

    # Smooth soft non-penetration barrier (zero during normal stance, prevents underground tunneling!)
    pen_err = (y_floor_true + 0.005) - foot_orig[[1, 4, 7, 10], :]
    pen_pos = 0.5 * (pen_err + ca.sqrt(pen_err**2 + 1e-6))
    J_pen = ca.sumsqr(pen_pos / 0.01)

    J = (
        80.0 * ca.sumsqr(np.sqrt(w_q) * (Qs - q_ref) / s_q)
        + 4.0 * ca.sumsqr((Qds - qd_ref) / s_qd)
        + 0.4 * ca.sumsqr(Qdds_sc)
        + 180.0 * ca.sumsqr((grf_l - grf_l_tgt) / bw)
        + 180.0 * ca.sumsqr((grf_r - grf_r_tgt) / bw)
        + 55.0 * J_cop
        + 6.0 * J_swing
        + 60.0 * J_pen
        + 10.0 * ca.sumsqr(tau_all[6:, :] / 100.0)
        + 16.0 * ca.sumsqr((tau_all[6:, 1:] - tau_all[6:, :-1]) / 100.0)
        + 8.0 * ca.sumsqr((Qdds[:, 1:] - Qdds[:, :-1]) / s_qdd)
        + 5.0 * ca.sumsqr((grf_l[:, 1:] - grf_l[:, :-1]) / bw)
        + 5.0 * ca.sumsqr((grf_r[:, 1:] - grf_r[:, :-1]) / bw)
    ) * h

    opti.minimize(J)
    opti.set_initial(Qs_sc, q_ref / s_q)
    opti.set_initial(Qds_sc, qd_ref / s_qd)
    opti.set_initial(Qdds_sc, qdd_ref / s_qdd)
    opti.solver(
        "ipopt",
        {"expand": True, "print_time": 0},
        {
            "print_level": 0,
            "max_iter": 500,
            "hessian_approximation": "limited-memory",
            "mu_strategy": "adaptive",
            "tol": 1e-4,
            "acceptable_tol": 1e-3,
        },
    )
    sol = opti.solve()
    q_loc, qd_loc, qdd_loc = sol.value(Qs), sol.value(Qds), sol.value(Qdds)

    # Apply exact Galilean treadmill transform if treadmill regime
    treadmill_speed = float(cfg.get("treadmill_speed_mps", 0.0))
    if treadmill_speed > 0.0:
        q_loc[idx["pelvis_tx"], :] -= treadmill_speed * t_grid
        qd_loc[idx["pelvis_tx"], :] -= treadmill_speed

    # Apply exact 3D heading yaw rotation & XZ translation
    yaw_deg = float(cfg.get("yaw_deg", 0.0))
    xz_off = tuple(cfg.get("xz_offset", (0.0, 0.0)))
    q_gt, qd_gt, qdd_gt = _rotate_trajectory_yaw(q_loc, qd_loc, qdd_loc, yaw_deg, xz_off)

    # Compute world-frame belt velocity vector (moves ground backward along -heading, so add +v_belt along heading!)
    psi = np.deg2rad(yaw_deg)
    # In right-handed Y-up: R_y(psi) @ [1, 0, 0] = [cos(psi), 0, -sin(psi)]
    v_belt_xz = (treadmill_speed * np.cos(psi), -treadmill_speed * np.sin(psi))

    dyn_gt = model_true.eval_dynamics_numpy(
        q_gt, qd_gt, qdd_gt, v_belt_xz=v_belt_xz, k_scale=k_scale_true, y_floor=y_floor_true
    )
    rxn_eval_gt = dyn_gt["rxn_l"] if eval_leg == "l" else dyn_gt["rxn_r"]
    moments_10_gt = model_true.extract_10dof_moments(dyn_gt["tau"], rxn_eval_gt, eval_leg)
    acts_gt = solve_exact_static_opt_gt(model_true, q_gt, qd_gt, dyn_gt["tau"], eval_leg)
    jcf_gt, mcf_gt = model_true.compute_joint_contact_and_mcf(q_gt, qd_gt, rxn_eval_gt, acts_gt, eval_leg)
    markers_gt = model_true.eval_markers_numpy(q_gt)

    return {
        "model": model_true,
        "time": t_grid,
        "q": q_gt,
        "qd": qd_gt,
        "qdd": qdd_gt,
        "grf_r": dyn_gt["grf_r"],
        "grf_l": dyn_gt["grf_l"],
        "cop_r": dyn_gt["cop_r"],
        "cop_l": dyn_gt["cop_l"],
        "tau": dyn_gt["tau"],
        "joint_moments": moments_10_gt,
        "pelvis_residual_force": dyn_gt["pelvis_residual_force"],
        "pelvis_residual_moment": dyn_gt["pelvis_residual_moment"],
        "jcf_compressive": jcf_gt,
        "mcf_knee": mcf_gt,
        "muscle_activations": acts_gt,
        "markers": markers_gt,
        "v_belt_xz": np.array(v_belt_xz, dtype=float),
        "yaw_deg": yaw_deg,
        "iters": sol.stats()["iter_count"],
        "status": sol.stats()["return_status"],
    }


def _smooth_noise(rng: np.random.Generator, n: int, std: float, fs: float, fc: float = 4.0) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=n)
    if n < 12 or std <= 0:
        return raw * std
    w = min(max(fc / (0.5 * fs), 0.02), 0.95)
    b, a = butter(2, w, btype="low")
    f = filtfilt(b, a, raw, padlen=min(9, n - 1))
    s = float(np.std(f))
    return f * (std / max(s, 1e-8))


def synthesize_observed_inputs(
    gt: Dict,
    cfg: Dict,
    out_dir: str,
    seed: int,
) -> Dict:
    """Create realistic smartphone-video markers.trc, ik_kinematics.mot, ml_grf.mot, trial_meta.json."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    t_gt = gt["time"]
    T_dur = float(t_gt[-1] - t_gt[0])
    eval_leg = str(cfg["eval_leg"]).lower()
    bw = gt["model"].bw_N
    psi = np.deg2rad(float(cfg.get("yaw_deg", 0.0)))
    R_yaw = Rotation.from_euler("y", psi).as_matrix()

    # 1. Sample 60 Hz video timeline for markers.trc and ik_kinematics.mot
    n_vid = int(round(T_dur * 60.0)) + 1
    t_vid = np.linspace(t_gt[0], t_gt[-1], n_vid)
    q_vid = np.vstack([np.interp(t_vid, t_gt, gt["q"][i]) for i in range(len(JOINTS_23))])

    # Non-stationary vertical global drift (OpenCap hip-midpoint camera drift!)
    drift_c0 = float(cfg.get("drift_c0", 0.022))
    drift_amp = float(cfg.get("drift_amp", 0.015))
    drift_freq = float(cfg.get("drift_freq", 0.75))
    drift_slope = float(cfg.get("drift_slope", 0.010))
    drift_phase = float(rng.uniform(0, 2 * np.pi))
    delta_y_vid = (
        drift_c0
        + drift_amp * np.sin(2.0 * np.pi * drift_freq * t_vid + drift_phase)
        + drift_slope * (t_vid - 0.5 * T_dur)
    )

    # Realistic smartphone-video joint angle noise (~3.0-4.2 deg)
    ang_noise_rad = np.deg2rad(float(cfg.get("ik_noise_deg", 3.2)))
    q_obs = q_vid.copy()
    for i, jn in enumerate(JOINTS_23):
        if jn == "pelvis_ty":
            q_obs[i] += delta_y_vid + _smooth_noise(rng, n_vid, 0.004, 60.0, 5.0)
        elif jn in ("pelvis_tx", "pelvis_tz"):
            q_obs[i] += _smooth_noise(rng, n_vid, 0.008, 60.0, 4.0)
        elif "mtp" in jn:
            q_obs[i] = 0.0  # video cannot track MTP angles well (matches Paper/boundsOpenSimAD!)
        else:
            q_obs[i] += _smooth_noise(rng, n_vid, ang_noise_rad * 0.75, 60.0, 4.5) + rng.normal(
                0.0, ang_noise_rad * 0.35, size=n_vid
            )

    in_deg = bool(cfg.get("ik_in_degrees", False))
    write_ik_mot(os.path.join(out_dir, "ik_kinematics.mot"), t_vid, q_obs, JOINTS_23, in_degrees=in_deg)

    # Compute observed markers from noisy kinematics + exact vertical drift + marker jitter
    mks_vid = gt["model"].eval_markers_numpy(q_vid)
    marker_names = list(mks_vid.keys())
    mk_noise_m = float(cfg.get("marker_noise_m", 0.0035))
    trc_units = str(cfg.get("trc_units", "m"))
    unit_scale = 1000.0 if trc_units == "mm" else 1.0
    mrk_cols = []
    for mn in marker_names:
        arr = mks_vid[mn].copy()
        arr[:, 1] += delta_y_vid
        arr += rng.normal(0.0, mk_noise_m, size=arr.shape)
        mrk_cols.append(arr * unit_scale)
    mrk_mat = np.hstack(mrk_cols)
    write_trc_file(t_vid, mrk_mat, marker_names, os.path.join(out_dir, "markers.trc"), units=trc_units)

    # 2. Sample 100 Hz ML-predicted GRF & corrupted raw COP (ml_grf.mot)
    n_grf = int(round(T_dur * 100.0)) + 1
    t_grf = np.linspace(t_gt[0], t_gt[-1], n_grf)

    def _interp3(arr3):
        return np.vstack([np.interp(t_grf, t_gt, arr3[c]) for c in range(3)])

    grf_r_gt100 = _interp3(gt["grf_r"])
    grf_l_gt100 = _interp3(gt["grf_l"])
    cop_r_gt100 = _interp3(gt["cop_r"])
    cop_l_gt100 = _interp3(gt["cop_l"])

    ml_grf_noise_bw = float(cfg.get("ml_grf_noise_bw", 0.045))
    ml_vgrf_scale_bias = float(cfg.get("ml_vgrf_scale_bias", 1.0))
    ml_cop_ap_err = float(cfg.get("ml_cop_ap_err_m", 0.065))
    ml_cop_ml_err = float(cfg.get("ml_cop_ml_err_m", 0.030))
    swing_leak_N = float(cfg.get("ml_swing_leak_N", 0.0))
    spike_N = float(cfg.get("ml_stance_spike_N", 0.0))

    grf_obs = {}
    cop_obs = {}
    for side, grf_s, cop_s in (("r", grf_r_gt100, cop_r_gt100), ("l", grf_l_gt100, cop_l_gt100)):
        st = grf_s[1] > 15.0
        g_o = grf_s.copy()
        # Smooth + high-freq ML force error during stance
        g_o[1] = g_o[1] * ml_vgrf_scale_bias
        for c, fac in ((0, 0.45), (1, 1.0), (2, 0.35)):
            err = _smooth_noise(rng, n_grf, ml_grf_noise_bw * bw * fac, 100.0, 5.0) + rng.normal(
                0.0, ml_grf_noise_bw * bw * fac * 0.25, size=n_grf
            )
            g_o[c, st] += err[st]
        g_o[1] = np.maximum(0.0, g_o[1])
        g_o[:, ~st] = 0.0

        # Adversarial swing-phase ghost leakage & mid-stance outlier spike (R10)
        if swing_leak_N > 0.0:
            sw = ~st
            if np.any(sw):
                g_o[1, sw] = swing_leak_N * (0.65 + 0.35 * np.sin(2.0 * np.pi * 2.5 * t_grf[sw]) ** 2)
                g_o[0, sw] = -0.15 * g_o[1, sw]
        if spike_N > 0.0 and side == eval_leg:
            st_idx = np.where(st)[0]
            if len(st_idx) > 12:
                mid_i = st_idx[len(st_idx) // 2]
                bump = spike_N * np.exp(-0.5 * ((np.arange(n_grf) - mid_i) / 2.2) ** 2)
                g_o[1] += bump

        # Corrupted raw ML COP (in heading frame, rotated back to world!)
        c_o = cop_s.copy()
        ap_bias = rng.choice([-1.0, 1.0]) * ml_cop_ap_err * 0.75
        ml_bias = rng.choice([-1.0, 1.0]) * ml_cop_ml_err * 0.85
        ap_jit = _smooth_noise(rng, n_grf, ml_cop_ap_err * 0.55, 100.0, 7.0) + rng.normal(0.0, 0.015, size=n_grf)
        ml_jit = _smooth_noise(rng, n_grf, ml_cop_ml_err * 0.50, 100.0, 6.0)
        # Rotate local [ap_err, 0, ml_err] into world frame!
        err_loc = np.vstack([ap_bias + ap_jit, np.zeros(n_grf), ml_bias + ml_jit])
        err_world = R_yaw @ err_loc
        c_o[:, st] += err_world[:, st]
        c_o[1, :] = 0.0
        c_o[:, ~st] = 0.0

        grf_obs[side] = g_o
        cop_obs[side] = c_o

    write_grf_mot(
        os.path.join(out_dir, "ml_grf.mot"),
        t_grf,
        grf_obs["r"],
        cop_obs["r"],
        grf_obs["l"],
        cop_obs["l"],
    )

    meta = {
        "trial_id": cfg["regime_id"],
        "subject_mass_kg": float(cfg["mass_kg"]),
        "subject_height_m": float(cfg["height_m"]),
        "foot_length_scale": float(cfg["foot_length_scale"]),
        "treadmill_speed_mps": float(cfg.get("treadmill_speed_mps", 0.0)),
        "treadmill_belt_velocity_xz": [float(gt["v_belt_xz"][0]), float(gt["v_belt_xz"][1])],
        "gait_style": "treadmill" if float(cfg.get("treadmill_speed_mps", 0.0)) > 0 else "overground",
        "eval_leg": eval_leg,
        "time_window": [float(t_gt[0]), float(t_gt[-1])],
        "n_mesh": int(cfg["n_mesh"]),
    }
    with open(os.path.join(out_dir, "trial_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"meta": meta, "delta_y_vid": delta_y_vid, "t_vid": t_vid}


def get_16_regime_configs() -> List[Dict]:
    base = dict(
        mass_kg=75.16,
        height_m=1.70,
        foot_length_scale=1.0,
        n_mesh=32,
        stride_T=1.10,
        duration=1.16,
        speed_mps=1.22,
        eval_leg="l",
        treadmill_speed_mps=0.0,
        yaw_deg=0.0,
        xz_offset=(0.0, 0.0),
        k_scale_true=1.0,
        y_floor_true=0.0,
        varus_rad=0.0,
        toe_out_rad=0.0,
        crouch_rad=0.0,
        stance_frac=0.62,
        stance_frac_other=0.62,
        phase_shift_other=0.50,
        asym_load_eval=1.0,
        vgrf_peak1=1.16,
        vgrf_peak2=1.14,
        vgrf_trough=0.78,
        ap_amp=0.19,
        ml_amp=0.055,
        drift_c0=0.025,
        drift_amp=0.014,
        drift_freq=0.75,
        drift_slope=0.008,
        ik_noise_deg=3.2,
        ik_in_degrees=False,
        trc_units="m",
        marker_noise_m=0.0035,
        ml_grf_noise_bw=0.042,
        ml_vgrf_scale_bias=1.0,
        ml_cop_ap_err_m=0.065,
        ml_cop_ml_err_m=0.032,
        ml_swing_leak_N=0.0,
        ml_stance_spike_N=0.0,
    )

    def mk(rid, **kw):
        d = dict(base)
        d["regime_id"] = rid
        d.update(kw)
        return d

    return [
        mk("R01_nominal_overground_l", mass_kg=74.0, height_m=1.71, speed_mps=1.22, drift_c0=0.024, drift_amp=0.012),
        mk("R02_nominal_overground_r", eval_leg="r", mass_kg=68.0, height_m=1.67, speed_mps=1.26, yaw_deg=-175.0, xz_offset=(1.2, -0.5), drift_c0=-0.028, drift_slope=0.018),
        mk("R03_severe_vertical_drift", mass_kg=78.5, height_m=1.75, speed_mps=1.18, stride_T=1.12, duration=1.18, drift_c0=0.048, drift_amp=0.034, drift_freq=0.85, drift_slope=-0.032, ik_noise_deg=3.5),
        mk("R04_oblique_heading_135", mass_kg=71.0, height_m=1.69, speed_mps=1.24, yaw_deg=135.0, xz_offset=(-0.8, 1.4), drift_c0=0.032, drift_amp=0.018),
        mk("R05_oblique_heading_m110_mm", eval_leg="r", mass_kg=80.0, height_m=1.77, speed_mps=1.25, yaw_deg=-110.0, xz_offset=(0.6, -1.1), trc_units="mm", ik_in_degrees=True, drift_c0=-0.035),
        mk("R06_treadmill_1p2", mass_kg=73.0, height_m=1.72, treadmill_speed_mps=1.20, speed_mps=1.20, drift_c0=0.030, drift_amp=0.015),
        mk("R07_treadmill_fast_1p6", eval_leg="r", mass_kg=76.0, height_m=1.76, treadmill_speed_mps=1.52, speed_mps=1.52, stride_T=0.98, duration=1.04, vgrf_peak1=1.26, vgrf_peak2=1.22, ap_amp=0.22, yaw_deg=45.0, drift_c0=-0.026),
        mk("R08_soft_shoe_compliance", mass_kg=77.0, height_m=1.73, k_scale_true=0.40, y_floor_true=0.010, drift_c0=0.035, drift_amp=0.016, ml_grf_noise_bw=0.035),
        mk("R09_rigid_barefoot_contact", eval_leg="r", mass_kg=69.5, height_m=1.68, k_scale_true=2.10, y_floor_true=-0.004, drift_c0=-0.030, drift_amp=0.018, ml_grf_noise_bw=0.035),
        mk("R10_ml_swing_leak_outliers", mass_kg=75.0, height_m=1.72, speed_mps=1.20, ml_swing_leak_N=125.0, ml_stance_spike_N=260.0, drift_c0=0.028, ml_cop_ap_err_m=0.080),
        mk("R11_ml_impulse_bias_drift", eval_leg="r", mass_kg=72.5, height_m=1.70, speed_mps=1.19, ml_vgrf_scale_bias=1.24, drift_c0=-0.022, drift_amp=0.015, ml_cop_ap_err_m=0.075),
        mk("R12_oa_varus_high_kam", mass_kg=84.0, height_m=1.74, speed_mps=1.12, stride_T=1.15, duration=1.20, varus_rad=0.11, ml_amp=0.078, vgrf_peak1=1.22, ml_cop_ml_err_m=0.044, drift_c0=0.030, ik_noise_deg=3.5),
        mk("R13_toe_out_retraining", eval_leg="r", mass_kg=81.0, height_m=1.73, speed_mps=1.16, toe_out_rad=0.28, ml_amp=0.042, ml_cop_ml_err_m=0.040, yaw_deg=28.0, drift_c0=0.026),
        mk("R14_crouch_flexed_knee", mass_kg=64.0, height_m=1.65, crouch_rad=0.32, speed_mps=0.94, stride_T=1.22, duration=1.26, vgrf_peak1=1.12, vgrf_peak2=1.10, vgrf_trough=0.84, drift_c0=0.032),
        mk("R15_heavy_tall_subject", mass_kg=96.0, height_m=1.86, foot_length_scale=1.08, speed_mps=1.28, k_scale_true=0.65, drift_c0=0.036, trc_units="mm"),
        mk("R16_asymmetric_antalgic_slow", eval_leg="l", mass_kg=58.0, height_m=1.60, foot_length_scale=0.94, speed_mps=0.92, stride_T=1.22, duration=1.26, stance_frac=0.60, stance_frac_other=0.66, phase_shift_other=0.48, asym_load_eval=0.92, ml_cop_ap_err_m=0.082, ml_cop_ml_err_m=0.038, ik_in_degrees=True),
    ]


def generate_suite(output_root: str, base_seed: int = 202601, only_smoke: bool = False):
    os.makedirs(output_root, exist_ok=True)
    if only_smoke:
        cfgs = [get_16_regime_configs()[0]]
        cfgs[0]["regime_id"] = "smoke_trial_01"
        cfgs[0]["drift_c0"] = 0.018
        cfgs[0]["drift_amp"] = 0.008
    else:
        cfgs = get_16_regime_configs()

    summary = []
    t_all = time.time()
    for i, cfg in enumerate(cfgs):
        rid = cfg["regime_id"]
        t0 = time.time()
        gt = generate_regime_ground_truth(cfg)
        obs_dir = os.path.join(output_root, "trials", rid) if not only_smoke else os.path.join(output_root, rid)
        obs_info = synthesize_observed_inputs(gt, cfg, obs_dir, seed=base_seed + i * 37)

        res_f = float(np.max(np.linalg.norm(gt["pelvis_residual_force"], axis=0)))
        res_m = float(np.max(np.linalg.norm(gt["pelvis_residual_moment"], axis=0)))
        bw = gt["model"].bw_N
        ht = gt["model"].height_m
        grf_eval = gt["grf_l"] if cfg["eval_leg"] == "l" else gt["grf_r"]
        st = grf_eval[1] > 20.0
        pk_vgrf = float(grf_eval[1].max() / bw)
        pk_kam = float(100.0 * np.max(gt["joint_moments"][3, st]) / (bw * ht)) if np.any(st) else 0.0
        pk_mcf = float(np.max(gt["mcf_knee"][st]) / bw) if np.any(st) else 0.0

        if not only_smoke:
            gt_dir = os.path.join(output_root, "ground_truth")
            os.makedirs(gt_dir, exist_ok=True)
            np.savez(
                os.path.join(gt_dir, f"{rid}_gt.npz"),
                time=gt["time"],
                q=gt["q"],
                qd=gt["qd"],
                qdd=gt["qdd"],
                grf_r=gt["grf_r"],
                grf_l=gt["grf_l"],
                cop_r=gt["cop_r"],
                cop_l=gt["cop_l"],
                tau=gt["tau"],
                joint_moments=gt["joint_moments"],
                pelvis_residual_force=gt["pelvis_residual_force"],
                pelvis_residual_moment=gt["pelvis_residual_moment"],
                jcf_compressive=gt["jcf_compressive"],
                mcf_knee=gt["mcf_knee"],
                muscle_activations=gt["muscle_activations"],
                v_belt_xz=gt["v_belt_xz"],
                yaw_deg=np.array([gt["yaw_deg"]]),
                delta_y_vid=obs_info["delta_y_vid"],
                t_vid=obs_info["t_vid"],
            )

        min_fy = float(min(gt["markers"][k][:, 1].min() for k in ("L_toe", "L_calc", "r_toe", "r_calc")))
        rec = {
            "regime_id": rid,
            "gen_sec": round(time.time() - t0, 2),
            "iters": int(gt["iters"]),
            "status": str(gt["status"]),
            "max_res_F_N": float(f"{res_f:.2e}"),
            "max_res_M_Nm": float(f"{res_m:.2e}"),
            "min_foot_y_m": round(min_fy, 4),
            "stance_frames": int(st.sum()),
            "peak_vGRF_BW": round(pk_vgrf, 3),
            "peak_KAM_BWht": round(pk_kam, 3),
            "peak_MCF_BW": round(pk_mcf, 3),
        }
        summary.append(rec)
        print(
            f"[{i+1:02d}/{len(cfgs):02d}] {rid:30s} {rec['gen_sec']:5.2f}s "
            f"resF={rec['max_res_F_N']:.1e}N minY={rec['min_foot_y_m']:+.3f} st={rec['stance_frames']:2d}/{cfg['n_mesh']+1} "
            f"pkGRF={rec['peak_vGRF_BW']:.2f}BW pkKAM={rec['peak_KAM_BWht']:.2f}%BWht pkMCF={rec['peak_MCF_BW']:.2f}BW",
            flush=True,
        )

    print(f"Total generation time: {time.time() - t_all:.1f}s")
    if not only_smoke:
        with open(os.path.join(output_root, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"base_seed": base_seed, "regimes": summary}, f, indent=2)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "smoke":
        generate_suite(os.path.join(ENV_DIR, "smoke_data"), base_seed=202600, only_smoke=True)
    elif mode == "dev":
        generate_suite(
            "/data/shared/benchmarks/bme-bench/authoring/bme-147-ieeetbme-integrating-machine-learn/dev-eval/suite_dev",
            base_seed=202601,
            only_smoke=False,
        )
    elif mode == "unseen":
        generate_suite(
            "/data/shared/benchmarks/bme-bench/authoring/bme-147-ieeetbme-integrating-machine-learn/dev-eval/suite_unseen",
            base_seed=202699,
            only_smoke=False,
        )
