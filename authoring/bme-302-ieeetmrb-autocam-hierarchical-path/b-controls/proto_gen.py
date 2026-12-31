"""Independent blind 13-regime workload generator and physics verifier (v4 calibrated)."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

BASE = np.eye(4)
BASE[:3, :3] = [[-1.0, 0.0, 0.0], [0.0, 0.5, math.sqrt(0.75)], [0.0, math.sqrt(0.75), -0.5]]
BASE[:3, 3] = [0.0, -0.215, 0.145]
BASE_INV = np.linalg.inv(BASE)
PICKUP = np.eye(4)
PICKUP[2, 3] = 0.045
HOME = np.array([0.0, 0.0, 0.15, 0.0, 0.0, 0.0])
STEP = np.array([0.032, 0.030, 0.0045, 0.065, 0.070, 0.070])
ACC = np.array([0.007, 0.006, 0.0010, 0.012, 0.014, 0.014])
LB = np.array([-4.7124, -0.9250, 0.00, -4.5379, -1.3963, -1.3963])
UB = np.array([4.7124, 0.9250, 0.24, 4.5379, 1.3963, 1.3963])
TAN_H = math.tan(math.radians(31.1))
TAN_V = math.tan(math.radians(24.4))
N_STEPS = 112
DT = 0.08
GUARD_TOL = 1e-8

REGIMES = [
    "R01_nominal_box_detour",
    "R02_delay_step_up_repeat",
    "R03_delay_step_down_skip",
    "R04_long_midclip_outage",
    "R05_end_clip_outage_high_delay",
    "R06_burst_gross_outliers",
    "R07_backlash_reversal_drift",
    "R08_floor_clearance_dive",
    "R09_viewing_cone_zy_limit",
    "R10_reach_wrist_envelope",
    "R11_tight_box_corridor_substep",
    "R12_fast_dynamic_reversal",
    "R13_compound_stress_all_faults",
]


def fk_wrist_batch(q):
    q = np.asarray(q, dtype=np.float64)
    shaft = Rotation.from_euler("YX", q[..., :2]).as_matrix()
    wrist = Rotation.from_euler("ZYX", q[..., 3:]).as_matrix()
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    T[..., :3, :3] = shaft @ wrist
    T[..., :3, 3] = shaft[..., :, 2] * q[..., 2, None]
    return BASE @ T


def fk_cam_batch(q):
    return fk_wrist_batch(q) @ PICKUP


T_HOME = fk_cam_batch(HOME)
P_HOME = T_HOME[:3, 3].copy()
Z_HOME = T_HOME[:3, 2].copy()
F_INIT = P_HOME + 0.110 * Z_HOME
N_INIT = -Z_HOME


def ik_from_cam_pose(p_cam, z_cam):
    z_cam = z_cam / np.linalg.norm(z_cam)
    z_w = np.array([0.0, 0.0, 1.0])
    x_cam = np.cross(z_w, z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    y_cam = y_cam / np.linalg.norm(y_cam)
    R_cam = np.column_stack([x_cam, y_cam, z_cam])
    t_wrist = p_cam - 0.045 * z_cam
    T_w = np.eye(4)
    T_w[:3, :3] = R_cam
    T_w[:3, 3] = t_wrist
    T_loc = BASE_INV @ T_w
    t_loc = T_loc[:3, 3]
    q2 = float(np.linalg.norm(t_loc))
    u = t_loc / q2
    q1 = float(math.asin(max(-1.0, min(1.0, -u[1]))))
    q0 = float(math.atan2(u[0], u[2]))
    R_shaft = Rotation.from_euler("YX", [q0, q1]).as_matrix()
    R_wrist = R_shaft.T @ T_loc[:3, :3]
    q3, q4, q5 = Rotation.from_matrix(R_wrist).as_euler("ZYX")
    return np.array([q0, q1, q2, q3, q4, q5], dtype=np.float64)


def smooth_ramp(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def smooth_bump(u, u0, u1):
    mid = 0.5 * (u0 + u1)
    hw = 0.5 * (u1 - u0)
    x = np.clip(np.abs(u - mid) / max(hw, 1e-9), 0.0, 1.0)
    return 1.0 - smooth_ramp(x)


def box_signed_gap(p, box):
    return np.max(np.maximum(box[0] - p, p - box[1]), axis=-1)


def _place_box_on_path(p_des, idx_box, half, z_shift, rng):
    """Place an exclusion box intersecting p_des[idx_box] while staying >= 18mm clear of P_HOME."""
    c_box = p_des[idx_box].copy()
    c_box[2] -= z_shift
    box = np.vstack([c_box - half, c_box + half])
    gap_home = float(box_signed_gap(P_HOME, box))
    if gap_home < 0.018:
        best_box = None
        for ax in (0, 1, 2):
            for sgn in (1.0, -1.0):
                b2 = box.copy()
                if sgn > 0:
                    shift = max(0.0, (P_HOME[ax] + 0.019) - b2[0, ax])
                else:
                    shift = min(0.0, (P_HOME[ax] - 0.019) - b2[1, ax])
                b2[:, ax] += shift
                if box_signed_gap(P_HOME, b2) >= 0.017 and np.any(box_signed_gap(p_des, b2) < -0.010):
                    best_box = b2
                    break
            if best_box is not None:
                break
        if best_box is not None:
            box = best_box
        else:
            dists = np.linalg.norm(p_des[24:92] - P_HOME[None, :], axis=1)
            k = 24 + int(np.argmax(dists))
            c_box = p_des[k].copy()
            c_box[2] -= z_shift * 0.5
            box = np.vstack([c_box - half, c_box + half])
            if box_signed_gap(P_HOME, box) < 0.018:
                diff = c_box - P_HOME
                ax = int(np.argmax(np.abs(diff)))
                if diff[ax] >= 0:
                    box[:, ax] += max(0.0, (P_HOME[ax] + 0.019) - box[0, ax])
                else:
                    box[:, ax] += min(0.0, (P_HOME[ax] - 0.019) - box[1, ax])
    return box


def generate_clip(regime_idx, clip_idx, master_seed=20260302):
    rng = np.random.default_rng(master_seed + regime_idx * 1009 + clip_idx * 37)
    regime = REGIMES[regime_idx]
    t_grid = np.arange(1, N_STEPS + 1, dtype=np.float64)
    u = t_grid / N_STEPS
    ramp = smooth_ramp(t_grid / 20.0)

    ph = rng.uniform(0.0, 2.0 * math.pi, size=6)
    sgn_x = 1.0 if (clip_idx % 2 == 0) else -1.0
    sgn_z = 1.0 if ((clip_idx // 2) % 2 == 0) else -1.0

    # Smooth dry-lab wire motion with brisk X/Z sweeps (clean delay observability, ideal max step <= 0.78)
    ax1 = rng.uniform(0.036, 0.046) * sgn_x
    ax2 = rng.uniform(0.008, 0.013) * rng.choice([-1.0, 1.0])
    ay1 = rng.uniform(0.010, 0.015) * rng.choice([-1.0, 1.0])
    ay2 = rng.uniform(0.002, 0.004)
    az1 = rng.uniform(0.012, 0.018) * sgn_z
    az2 = rng.uniform(0.004, 0.007)

    f1 = rng.uniform(0.75, 0.98)
    f2 = rng.uniform(1.35, 1.70)

    dx = ramp * (ax1 * np.sin(2 * math.pi * f1 * u) + ax2 * (np.cos(2 * math.pi * f2 * u + ph[0]) - math.cos(ph[0])))
    dy = ramp * (ay1 * (np.sin(2 * math.pi * 0.78 * f1 * u + 0.3) - math.sin(0.3)) + ay2 * np.sin(2 * math.pi * 1.15 * u))
    dz = ramp * (az1 * np.sin(2 * math.pi * 0.85 * f1 * u) + az2 * (1.0 - np.cos(2 * math.pi * 1.25 * u)))

    yaw_a = rng.uniform(0.11, 0.17) * sgn_x
    elev_a = rng.uniform(0.05, 0.08)
    yaw = ramp * yaw_a * (np.sin(2 * math.pi * 0.85 * f1 * u + 0.2) - math.sin(0.2))
    elev_delta = ramp * elev_a * (np.sin(2 * math.pi * 0.72 * u + ph[1]) - math.sin(ph[1]))

    if regime == "R08_floor_clearance_dive":
        bump = smooth_bump(u, 0.14, 0.86)
        dz = 0.4 * dz - rng.uniform(0.024, 0.030) * bump
        elev_delta = 0.35 * elev_delta - rng.uniform(0.24, 0.30) * bump
    elif regime == "R09_viewing_cone_zy_limit":
        bump = smooth_bump(u, 0.12, 0.88)
        dx = 0.45 * dx + sgn_x * 0.012 * bump
        dy = 0.3 * dy
        yaw = 0.2 * yaw + sgn_x * rng.uniform(0.76, 0.85) * bump
        elev_delta = 0.2 * elev_delta + rng.uniform(0.50, 0.58) * bump
    elif regime == "R10_reach_wrist_envelope":
        # Push ideal q2 to ~0.246..0.256 (>0.24 on 16/16) while keeping ||f - T_BASE|| <= 0.382 (100% feasible!)
        bump = smooth_bump(u, 0.12, 0.88)
        dx = 0.45 * dx
        dy = 0.15 * dy + rng.uniform(0.074, 0.082) * bump
        dz = 0.3 * dz - rng.uniform(0.018, 0.024) * bump
        elev_delta = 0.2 * elev_delta + rng.uniform(0.24, 0.32) * bump
    elif regime == "R12_fast_dynamic_reversal":
        ramp = smooth_ramp(t_grid / 16.0)
        dx = ramp * (sgn_x * rng.uniform(0.038, 0.044) * np.sin(2 * math.pi * 1.05 * u) + 0.009 * np.sin(2 * math.pi * 1.90 * u))
        dy = ramp * (rng.uniform(0.010, 0.014) * np.sin(2 * math.pi * 0.98 * u))
        dz = ramp * (sgn_z * rng.uniform(0.012, 0.016) * np.sin(2 * math.pi * 1.10 * u))
        yaw = ramp * (sgn_x * rng.uniform(0.14, 0.20) * np.sin(2 * math.pi * 1.05 * u))
        elev_delta = ramp * (rng.uniform(0.05, 0.08) * np.sin(2 * math.pi * 1.00 * u))
    elif regime == "R13_compound_stress_all_faults":
        bump = smooth_bump(u, 0.14, 0.86)
        if clip_idx % 2 == 0:
            dz = 0.45 * dz - rng.uniform(0.022, 0.028) * bump
            elev_delta = 0.35 * elev_delta - rng.uniform(0.20, 0.26) * bump
        else:
            dx = 0.45 * dx + sgn_x * 0.012 * bump
            dy = 0.3 * dy
            yaw = 0.2 * yaw + sgn_x * rng.uniform(0.76, 0.84) * bump
            elev_delta = 0.2 * elev_delta + rng.uniform(0.48, 0.56) * bump

    f_true = F_INIT[None, :] + np.column_stack([dx, dy, dz])
    elev = math.radians(30.0) + np.clip(elev_delta, -0.42, 0.72)
    n_true = np.column_stack([
        np.sin(yaw) * np.cos(elev),
        -np.cos(yaw) * np.cos(elev),
        np.sin(elev),
    ])
    n_true = n_true / np.linalg.norm(n_true, axis=1, keepdims=True)
    p_des = f_true + 0.110 * n_true

    # Place box (sized for ~22-30mm detour -> optimal Placement ~1.8-2.6)
    if regime in ("R08_floor_clearance_dive", "R09_viewing_cone_zy_limit", "R10_reach_wrist_envelope"):
        idx_box = int(rng.integers(74, 92))
        half = np.array([rng.uniform(0.016, 0.021), rng.uniform(0.015, 0.020), rng.uniform(0.015, 0.020)])
        box = _place_box_on_path(p_des, idx_box, half, rng.uniform(0.004, 0.008), rng)
    elif regime == "R11_tight_box_corridor_substep":
        speed = np.linalg.norm(np.diff(p_des, axis=0), axis=1)
        idx_box = 28 + int(np.argmax(speed[28:82]))
        half = np.array([rng.uniform(0.024, 0.030), rng.uniform(0.022, 0.028), rng.uniform(0.022, 0.028)])
        box = _place_box_on_path(p_des, idx_box, half, rng.uniform(0.005, 0.010), rng)
    else:
        idx_box = int(rng.integers(32, 78))
        half = np.array([rng.uniform(0.022, 0.028), rng.uniform(0.020, 0.026), rng.uniform(0.020, 0.026)])
        box = _place_box_on_path(p_des, idx_box, half, rng.uniform(0.005, 0.010), rng)

    # Build true tool transform with slow flex + reversal backlash + sample noise
    tool = np.zeros((N_STEPS, 4, 4), dtype=np.float64)
    tool[:, 3, 3] = 1.0
    z_w = np.array([0.0, 0.0, 1.0])
    twist = 0.22 * np.sin(2 * math.pi * 0.6 * u + ph[2])

    if regime in ("R07_backlash_reversal_drift", "R13_compound_stress_all_faults"):
        bias_p = rng.uniform(-0.024, 0.024, size=3)
        flex_p_amp = rng.uniform(0.005, 0.010, size=3)
        backlash_p_amp = rng.uniform(0.0018, 0.0032, size=3)
        bias_r = rng.uniform(-0.07, 0.07, size=3)
        flex_r_amp = rng.uniform(0.02, 0.038, size=3)
        backlash_r_amp = rng.uniform(0.010, 0.018, size=3)
        tool_noise_p = 0.00035
        tool_noise_r = 0.0026
    else:
        bias_p = rng.uniform(-0.016, 0.016, size=3)
        flex_p_amp = rng.uniform(0.0025, 0.0055, size=3)
        backlash_p_amp = rng.uniform(0.0005, 0.0012, size=3)
        bias_r = rng.uniform(-0.045, 0.045, size=3)
        flex_r_amp = rng.uniform(0.010, 0.018, size=3)
        backlash_r_amp = rng.uniform(0.004, 0.008, size=3)
        tool_noise_p = 0.00028
        tool_noise_r = 0.0020

    vel = np.diff(np.vstack([F_INIT[None, :], f_true]), axis=0)
    bl_state = np.zeros((N_STEPS, 3), dtype=np.float64)
    for i in range(N_STEPS):
        s_v = np.tanh(vel[i] / 0.0010)
        bl_state[i] = s_v if i == 0 else 0.75 * bl_state[i - 1] + 0.25 * s_v

    drift_p = (
        bias_p[None, :]
        + flex_p_amp[None, :] * np.column_stack([
            np.sin(2 * math.pi * 0.28 * u + ph[3]),
            np.cos(2 * math.pi * 0.22 * u + ph[4]),
            np.sin(2 * math.pi * 0.32 * u + ph[5]),
        ])
        + backlash_p_amp[None, :] * bl_state
    )
    drift_r = (
        bias_r[None, :]
        + flex_r_amp[None, :] * np.column_stack([
            np.cos(2 * math.pi * 0.26 * u + ph[3]),
            np.sin(2 * math.pi * 0.30 * u + ph[4]),
            np.cos(2 * math.pi * 0.24 * u + ph[5]),
        ])
        + backlash_r_amp[None, :] * bl_state
    )

    for i in range(N_STEPS):
        n_i = n_true[i]
        c0 = np.cross(n_i, z_w)
        c0 = c0 / np.linalg.norm(c0)
        c2 = np.cross(c0, n_i)
        c2 = c2 / np.linalg.norm(c2)
        R_base_tool = np.column_stack([c0, n_i, c2]) @ Rotation.from_euler("y", twist[i]).as_matrix()
        R_err = Rotation.from_rotvec(drift_r[i] + rng.normal(0.0, tool_noise_r, size=3)).as_matrix()
        R_meas = R_err @ R_base_tool
        f_meas = f_true[i] + drift_p[i] + rng.normal(0.0, tool_noise_p, size=3)
        tool[i, :3, :3] = R_meas
        tool[i, :3, 3] = f_meas - 0.033 * R_meas[:, 2]

    # Build optical readout `fix`
    delay = np.zeros(N_STEPS, dtype=int)
    if regime == "R01_nominal_box_detour":
        delay[:] = int(rng.integers(0, 3))
    elif regime == "R02_delay_step_up_repeat":
        d0 = int(rng.integers(0, 2))
        d1 = int(rng.integers(d0 + 2, 5))
        t_chg = int(rng.integers(38, 74))
        delay[:t_chg] = d0
        delay[t_chg:] = d1
    elif regime == "R03_delay_step_down_skip":
        d0 = int(rng.integers(2, 5))
        d1 = int(rng.integers(0, d0 - 1))
        t_chg = int(rng.integers(38, 74))
        delay[:t_chg] = d0
        delay[t_chg:] = d1
    elif regime == "R05_end_clip_outage_high_delay":
        delay[:] = int(rng.integers(3, 5))
    elif regime == "R13_compound_stress_all_faults":
        if clip_idx % 2 == 0:
            d0, d1 = int(rng.integers(0, 2)), int(rng.integers(3, 5))
        else:
            d0, d1 = int(rng.integers(3, 5)), int(rng.integers(0, 2))
        t_chg = int(rng.integers(40, 72))
        delay[:t_chg] = d0
        delay[t_chg:] = d1
    else:
        delay[:] = int(rng.integers(1, 4))

    src = np.arange(N_STEPS) - delay
    sigma_p_fix = rng.uniform(0.00025, 0.00042)
    sigma_n_fix = math.radians(rng.uniform(0.70, 1.15))

    fix = np.full((N_STEPS, 6), np.nan, dtype=np.float64)
    for i in range(N_STEPS):
        s = src[i]
        if 0 <= s < N_STEPS:
            p_m = f_true[s] + rng.normal(0.0, sigma_p_fix, size=3)
            rv = rng.normal(0.0, sigma_n_fix, size=3)
            n_m = Rotation.from_rotvec(rv).as_matrix() @ n_true[s]
            n_m = n_m / np.linalg.norm(n_m)
            fix[i, :3] = p_m
            fix[i, 3:] = n_m

    if regime in ("R02_delay_step_up_repeat", "R07_backlash_reversal_drift", "R13_compound_stress_all_faults"):
        for _ in range(int(rng.integers(2, 5))):
            k = int(rng.integers(10, N_STEPS - 5))
            if np.isfinite(fix[k - 1]).all():
                fix[k] = fix[k - 1]

    if regime == "R04_long_midclip_outage":
        t0 = int(rng.integers(30, 66))
        dur = int(rng.integers(14, 20))
        fix[t0 : t0 + dur] = np.nan
    elif regime == "R05_end_clip_outage_high_delay":
        dur = int(rng.integers(9, 14))
        fix[N_STEPS - dur :] = np.nan
    elif regime == "R07_backlash_reversal_drift":
        for t0 in (int(rng.integers(24, 42)), int(rng.integers(68, 86))):
            fix[t0 : t0 + int(rng.integers(6, 10))] = np.nan
    elif regime == "R13_compound_stress_all_faults":
        t0 = int(rng.integers(22, 78))
        dur = int(rng.integers(9, 13))
        fix[t0 : t0 + dur] = np.nan
    elif regime in ("R08_floor_clearance_dive", "R09_viewing_cone_zy_limit", "R10_reach_wrist_envelope", "R11_tight_box_corridor_substep", "R12_fast_dynamic_reversal"):
        t0 = int(rng.integers(25, 85))
        fix[t0 : t0 + int(rng.integers(4, 8))] = np.nan

    if regime in ("R06_burst_gross_outliers", "R13_compound_stress_all_faults"):
        n_bursts = int(rng.integers(4, 7)) if regime == "R06_burst_gross_outliers" else int(rng.integers(3, 5))
        for _ in range(n_bursts):
            k = int(rng.integers(6, N_STEPS - 4))
            blen = int(rng.integers(1, 4))
            jump = rng.normal(0.0, 1.0, size=3)
            jump = jump / np.linalg.norm(jump) * rng.uniform(0.018, 0.055)
            ang = math.radians(rng.uniform(18.0, 45.0))
            ax = rng.normal(0.0, 1.0, size=3); ax /= np.linalg.norm(ax)
            R_out = Rotation.from_rotvec(ax * ang).as_matrix()
            for j in range(k, min(k + blen, N_STEPS)):
                if np.isfinite(fix[j]).all():
                    fix[j, :3] += jump
                    n_bad = R_out @ fix[j, 3:]
                    n_bad /= np.linalg.norm(n_bad)
                    if np.dot(n_bad, n_true[max(0, src[j])]) > 0.15:
                        fix[j, 3:] = n_bad
    elif regime != "R01_nominal_box_detour":
        for _ in range(2):
            k = int(rng.integers(8, N_STEPS - 6))
            if np.isfinite(fix[k]).all():
                jump = rng.normal(0.0, 1.0, size=3)
                jump = jump / np.linalg.norm(jump) * rng.uniform(0.015, 0.035)
                fix[k, :3] += jump

    obs = {"tool": tool, "fix": fix, "box": box.astype(np.float64)}
    truth = {"f": f_true, "n": n_true, "box": box.astype(np.float64), "regime": regime, "delay": delay}
    return obs, truth


def evaluate_clip(q, truth):
    q = np.asarray(q, dtype=np.float64)
    f_true = truth["f"]
    n_true = truth["n"]
    box = truth["box"]
    N = len(f_true)

    violations = {}
    def record_viol(name, val):
        if val > GUARD_TOL:
            violations[name] = max(violations.get(name, 0.0), float(val))

    if q.shape != (N, 6) or not np.isfinite(q).all():
        return {"ok": False, "violations": {"invalid_shape_or_nan": 1.0}}

    record_viol("joint_lb", float(np.max(LB[None, :] - q)))
    record_viol("joint_ub", float(np.max(q - UB[None, :])))

    q_ext = np.vstack([HOME[None, :], HOME[None, :], q])
    dq = np.diff(q_ext[1:], axis=0)
    ddq = np.diff(q_ext, n=2, axis=0)

    record_viol("step", float(np.max(np.abs(dq / STEP[None, :]) - 1.0)))
    record_viol("acc", float(np.max(np.abs(ddq / ACC[None, :]) - 1.0)))

    T_w = fk_wrist_batch(q)
    T_c = T_w @ PICKUP
    p_end = T_c[:, :3, 3]
    p_prev = np.vstack([P_HOME[None, :], p_end[:-1]])
    opt_step = np.linalg.norm(p_end - p_prev, axis=1)
    record_viol("optical_step", float(np.max(opt_step - 0.015)))

    q_prev = np.vstack([HOME[None, :], q[:-1]])
    f_prev = np.vstack([F_INIT[None, :], f_true[:-1]])
    for s in (0.25, 0.5, 0.75, 1.0):
        qs = (1.0 - s) * q_prev + s * q
        fs = (1.0 - s) * f_prev + s * f_true
        Ts = fk_cam_batch(qs)
        ps = Ts[:, :3, 3]
        xs = Ts[:, :3, 0]
        ys = Ts[:, :3, 1]
        zs = Ts[:, :3, 2]
        rs = fs - ps
        ds = np.linalg.norm(rs, axis=1)
        record_viol("p_z", float(np.max(0.018 - ps[:, 2])))
        record_viol("z_y", float(np.max(0.35 - zs[:, 1])))
        record_viol("min_dist", float(np.max(0.080 - ds)))
        gap = box_signed_gap(ps, box)
        record_viol("box", float(np.max(-gap)))
        u_c = np.einsum("ij,ij->i", xs, rs)
        v_c = np.einsum("ij,ij->i", ys, rs)
        w_c = np.einsum("ij,ij->i", zs, rs)
        record_viol("fov_u", float(np.max(np.abs(u_c) - w_c * TAN_H)))
        record_viol("fov_v", float(np.max(np.abs(v_c) - w_c * TAN_V)))

    r = f_true - p_end
    d = np.linalg.norm(r, axis=1)
    x = T_c[:, :3, 0]
    z = T_c[:, :3, 2]
    b = np.clip(np.einsum("ij,ij->i", r, z) / d, -1.0, 1.0)
    a = np.clip(np.abs(x[:, 2]), -1.0, 1.0)
    e = d - 0.110

    aim_deg = np.degrees(np.arccos(b))
    range_mm = 1000.0 * e
    horizon_deg = np.degrees(np.arcsin(a))
    acc_norm = ddq / ACC[None, :]

    t_w_ideal = f_true + 0.155 * n_true
    L = np.linalg.norm(T_w[:, :3, 3] - t_w_ideal, axis=1)
    O = (1.0 - b) + 0.5 * a

    def huber(s, t):
        as_ = np.abs(s)
        return np.where(as_ <= t, 0.5 * s**2, t * (as_ - 0.5 * t))

    placement = 1000.0 * (15.0 * huber(L, 0.010) + 30.0 * huber(O, 0.170) + 25.0 * huber(e, 0.020))

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "aim_deg": aim_deg,
        "range_mm": range_mm,
        "horizon_deg": horizon_deg,
        "acc_norm": acc_norm,
        "placement": placement,
    }
