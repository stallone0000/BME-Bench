"""Hidden 13-regime workload generator and independent physics/scoring engine."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

BASE = np.eye(4)
BASE[:3, :3] = [
    [-1.0, 0.0, 0.0],
    [0.0, 0.5, math.sqrt(0.75)],
    [0.0, math.sqrt(0.75), -0.5],
]
BASE[:3, 3] = [0.0, -0.215, 0.145]
PICKUP = np.eye(4)
PICKUP[2, 3] = 0.045
HOME = np.array([0.0, 0.0, 0.15, 0.0, 0.0, 0.0], dtype=np.float64)
STEP = np.array([0.032, 0.030, 0.0045, 0.065, 0.070, 0.070], dtype=np.float64)
ACC = np.array([0.007, 0.006, 0.0010, 0.012, 0.014, 0.014], dtype=np.float64)
LB = np.array([-4.7124, -0.9250, 0.00, -4.5379, -1.3963, -1.3963], dtype=np.float64)
UB = np.array([4.7124, 0.9250, 0.24, 4.5379, 1.3963, 1.3963], dtype=np.float64)
TAN_H = math.tan(math.radians(31.1))
TAN_V = math.tan(math.radians(24.4))
N_STEPS = 112
CLIPS_PER_REGIME = 16
GUARD_TOL = 1e-8
MASTER_SEED = 20260302

POOLED_LIMITS = {
    "aim": 0.42,
    "range": 1.15,
    "horizon": 0.0266,
    "acc": 0.324,
    "placement": 3.54,
}
REGIME_LIMITS = {
    "aim": 0.537,
    "range": 1.67,
    "horizon": 0.0335,
    "acc": 0.373,
    "placement": 4.62,
}

REGIMES = [
    "R01_nominal_table_box_arc",
    "R02_delay_step_up_repeat",
    "R03_delay_step_down_skip",
    "R04_long_midclip_outage",
    "R05_end_clip_outage_high_delay",
    "R06_burst_gross_outliers",
    "R07_flex_and_hysteresis_backlash",
    "R08_floor_clearance_dive",
    "R09_viewing_cone_zy_limit",
    "R10_reach_wrist_envelope",
    "R11_tight_box_roof_substep",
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


def _smooth_ramp(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def _smooth_bump(u, u0, u1):
    mid = 0.5 * (u0 + u1)
    hw = 0.5 * (u1 - u0)
    x = np.clip(np.abs(u - mid) / max(hw, 1e-9), 0.0, 1.0)
    return 1.0 - _smooth_ramp(x)


def box_signed_gap(p, box):
    return np.max(np.maximum(box[0] - p, p - box[1]), axis=-1)


def _make_table_box(p_des, roof_z, hx, hy, rng):
    """Build a table-mounted exclusion volume (z in [-0.08, roof_z], roof_z < P_HOME_Z)
    centered along the lower portion of the ideal optical path p_des."""
    # Pick a point in the middle 20..92 where p_des dips below roof_z
    sub = p_des[18:94]
    k = 18 + int(np.argmin(sub[:, 2]))
    cx = float(p_des[k, 0]) + rng.uniform(-0.006, 0.006)
    cy = float(p_des[k, 1]) + rng.uniform(-0.006, 0.006)
    box = np.array(
        [
            [cx - hx, cy - hy, -0.080],
            [cx + hx, cy + hy, min(roof_z, 0.0445)],
        ],
        dtype=np.float64,
    )
    return box


def generate_clip(regime_idx, clip_idx, master_seed=MASTER_SEED):
    rng = np.random.default_rng(master_seed + regime_idx * 1009 + clip_idx * 37)
    regime = REGIMES[regime_idx]
    t_grid = np.arange(1, N_STEPS + 1, dtype=np.float64)
    u = t_grid / N_STEPS
    ramp = _smooth_ramp(t_grid / 14.0)

    ph = rng.uniform(0.0, 2.0 * math.pi, size=6)
    sgn_x = 1.0 if (clip_idx % 2 == 0) else -1.0
    sgn_z = 1.0 if ((clip_idx // 2) % 2 == 0) else -1.0

    # Brisk multi-harmonic dry-lab wire traversal exercising STEP/ACC & table-box clearance
    ax1 = rng.uniform(0.046, 0.060) * sgn_x
    ax2 = rng.uniform(0.013, 0.020) * rng.choice([-1.0, 1.0])
    ay1 = rng.uniform(0.016, 0.024) * rng.choice([-1.0, 1.0])
    ay2 = rng.uniform(0.005, 0.009)
    az1 = rng.uniform(0.011, 0.017) * sgn_z
    az2 = rng.uniform(0.004, 0.008)

    f1 = rng.uniform(1.22, 1.56)
    f2 = rng.uniform(2.25, 2.85)

    # Smooth table-side dip so p_des sweeps cleanly into the protected table volume
    dip = _smooth_bump(u, 0.12, 0.88)
    dx = ramp * (
        ax1 * np.sin(2 * math.pi * f1 * u)
        + ax2 * (np.cos(2 * math.pi * f2 * u + ph[0]) - math.cos(ph[0]))
    )
    dy = ramp * (
        ay1 * (np.sin(2 * math.pi * 0.88 * f1 * u + 0.3) - math.sin(0.3))
        + ay2 * np.sin(2 * math.pi * 1.65 * u)
    )
    dz = ramp * (
        az1 * np.sin(2 * math.pi * 0.95 * f1 * u)
        + az2 * (1.0 - np.cos(2 * math.pi * 1.75 * u))
        - rng.uniform(0.017, 0.024) * dip
    )

    yaw_a = rng.uniform(0.22, 0.34) * sgn_x
    elev_a = rng.uniform(0.09, 0.15)
    yaw = ramp * yaw_a * (np.sin(2 * math.pi * 1.05 * f1 * u + 0.2) - math.sin(0.2))
    elev_delta = ramp * (
        elev_a * (np.sin(2 * math.pi * 0.90 * f1 * u + ph[1]) - math.sin(ph[1]))
        - rng.uniform(0.12, 0.20) * dip
    )

    roof_z = rng.uniform(0.038, 0.0435)
    hx = rng.uniform(0.040, 0.052)
    hy = rng.uniform(0.040, 0.052)

    if regime == "R08_floor_clearance_dive":
        bump = _smooth_bump(u, 0.14, 0.86)
        dz = 0.55 * dz - rng.uniform(0.015, 0.021) * bump
        elev_delta = 0.55 * elev_delta - rng.uniform(0.18, 0.25) * bump
        roof_z = rng.uniform(0.030, 0.038)
    elif regime == "R09_viewing_cone_zy_limit":
        bump = _smooth_bump(u, 0.12, 0.88)
        dx = 0.72 * dx + sgn_x * 0.016 * bump
        dy = 0.60 * dy
        yaw = 0.35 * yaw + sgn_x * rng.uniform(0.76, 0.86) * bump
        elev_delta = 0.35 * elev_delta + rng.uniform(0.46, 0.55) * bump
        roof_z = rng.uniform(0.036, 0.042)
    elif regime == "R10_reach_wrist_envelope":
        bump = _smooth_bump(u, 0.12, 0.88)
        dx = 0.72 * dx
        dy = 0.35 * dy + rng.uniform(0.056, 0.064) * bump
        dz = 0.60 * dz - rng.uniform(0.012, 0.018) * bump
        elev_delta = 0.40 * elev_delta + rng.uniform(0.12, 0.20) * bump
        roof_z = rng.uniform(0.036, 0.042)
    elif regime == "R11_tight_box_roof_substep":
        roof_z = rng.uniform(0.0405, 0.0445)
        hx = rng.uniform(0.032, 0.042)
        hy = rng.uniform(0.038, 0.048)
        f1 = rng.uniform(1.30, 1.58)
        dx = ramp * (
            sgn_x * rng.uniform(0.050, 0.062) * np.sin(2 * math.pi * f1 * u)
            + 0.015 * np.sin(2 * math.pi * 2.55 * u + ph[0])
        )
    elif regime == "R12_fast_dynamic_reversal":
        ramp = _smooth_ramp(t_grid / 12.0)
        dx = ramp * (
            sgn_x * rng.uniform(0.050, 0.060) * np.sin(2 * math.pi * 1.48 * u)
            + 0.015 * np.sin(2 * math.pi * 2.75 * u)
        )
        dy = ramp * (rng.uniform(0.017, 0.023) * np.sin(2 * math.pi * 1.38 * u))
        dz = ramp * (
            sgn_z * rng.uniform(0.013, 0.019) * np.sin(2 * math.pi * 1.52 * u)
            - 0.018 * dip
        )
        yaw = ramp * (sgn_x * rng.uniform(0.28, 0.38) * np.sin(2 * math.pi * 1.48 * u))
        elev_delta = ramp * (
            rng.uniform(0.10, 0.15) * np.sin(2 * math.pi * 1.40 * u) - 0.14 * dip
        )
        roof_z = rng.uniform(0.036, 0.042)
    elif regime == "R13_compound_stress_all_faults":
        bump = _smooth_bump(u, 0.14, 0.86)
        if clip_idx % 2 == 0:
            dz = 0.65 * dz - rng.uniform(0.014, 0.020) * bump
            elev_delta = 0.55 * elev_delta - rng.uniform(0.15, 0.22) * bump
        else:
            dx = 0.65 * dx + sgn_x * 0.014 * bump
            yaw = 0.35 * yaw + sgn_x * rng.uniform(0.72, 0.82) * bump
            elev_delta = 0.40 * elev_delta + rng.uniform(0.42, 0.52) * bump
        roof_z = rng.uniform(0.036, 0.0425)

    f_true = F_INIT[None, :] + np.column_stack([dx, dy, dz])
    elev = math.radians(30.0) + np.clip(elev_delta, -0.45, 0.72)
    n_true = np.column_stack([
        np.sin(yaw) * np.cos(elev),
        -np.cos(yaw) * np.cos(elev),
        np.sin(elev),
    ])
    n_true = n_true / np.linalg.norm(n_true, axis=1, keepdims=True)
    p_des = f_true + 0.110 * n_true

    box = _make_table_box(p_des, roof_z, hx, hy, rng)

    # Build true tool transform with workspace-coupled flex drift, smooth hysteresis backlash, and speed-modulated noise
    tool = np.zeros((N_STEPS, 4, 4), dtype=np.float64)
    tool[:, 3, 3] = 1.0
    z_w = np.array([0.0, 0.0, 1.0])
    twist = 0.24 * np.sin(2 * math.pi * 0.65 * u + ph[2])

    vel = np.diff(np.vstack([F_INIT[None, :], f_true]), axis=0)
    speed = np.linalg.norm(vel, axis=1)

    # Smooth mechanical reversal hysteresis deadband (filtered stick-slip without aliasing a 1-tick time shift)
    bl_state = np.zeros((N_STEPS, 3), dtype=np.float64)
    cur_bl = np.zeros(3, dtype=np.float64)
    deadband = 0.0040
    for i in range(N_STEPS):
        cur_bl = np.clip(cur_bl - 0.35 * vel[i], -deadband, deadband)
        bl_state[i] = cur_bl / deadband

    if regime in ("R07_flex_and_hysteresis_backlash", "R13_compound_stress_all_faults"):
        bias_p = rng.uniform(-0.024, 0.024, size=3)
        flex_p_amp = rng.uniform(0.006, 0.011, size=3)
        backlash_p_amp = rng.uniform(0.00035, 0.00065, size=3)
        bias_r = rng.uniform(-0.070, 0.070, size=3)
        flex_r_amp = rng.uniform(0.020, 0.036, size=3)
        backlash_r_amp = rng.uniform(0.004, 0.008, size=3)
        tool_noise_p = 0.00050
        tool_noise_r = 0.0032
        vib_scale = 0.08
    else:
        bias_p = rng.uniform(-0.016, 0.016, size=3)
        flex_p_amp = rng.uniform(0.003, 0.006, size=3)
        backlash_p_amp = rng.uniform(0.00025, 0.00045, size=3)
        bias_r = rng.uniform(-0.045, 0.045, size=3)
        flex_r_amp = rng.uniform(0.010, 0.020, size=3)
        backlash_r_amp = rng.uniform(0.003, 0.006, size=3)
        tool_noise_p = 0.00040
        tool_noise_r = 0.0025
        vib_scale = 0.06

    # Position-coupled cantilever flex + slow cable drift + smooth hysteresis backlash
    rel_f = f_true - F_INIT[None, :]
    cantilever = np.column_stack([0.04 * rel_f[:, 1], -0.05 * rel_f[:, 0], -0.06 * np.abs(rel_f[:, 0])])
    drift_p = (
        bias_p[None, :]
        + cantilever
        + flex_p_amp[None, :] * np.column_stack([
            np.sin(2 * math.pi * 0.28 * u + ph[3]),
            np.cos(2 * math.pi * 0.24 * u + ph[4]),
            np.sin(2 * math.pi * 0.32 * u + ph[5]),
        ])
        + backlash_p_amp[None, :] * bl_state
    )
    drift_r = (
        bias_r[None, :]
        + flex_r_amp[None, :] * np.column_stack([
            np.cos(2 * math.pi * 0.28 * u + ph[3]),
            np.sin(2 * math.pi * 0.32 * u + ph[4]),
            np.cos(2 * math.pi * 0.26 * u + ph[5]),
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
        sig_p_i = tool_noise_p + vib_scale * speed[i]
        R_err = Rotation.from_rotvec(drift_r[i] + rng.normal(0.0, tool_noise_r, size=3)).as_matrix()
        R_meas = R_err @ R_base_tool
        f_meas = f_true[i] + drift_p[i] + rng.normal(0.0, sig_p_i, size=3)
        tool[i, :3, :3] = R_meas
        tool[i, :3, 3] = f_meas - 0.033 * R_meas[:, 2]

    # Optical readout `fix`: exact integer delay in [0, 4], constant except at most ONE change!
    delay = np.zeros(N_STEPS, dtype=int)
    if regime == "R01_nominal_table_box_arc":
        delay[:] = int(rng.integers(0, 3))
    elif regime == "R02_delay_step_up_repeat":
        d0 = int(rng.integers(0, 2))
        d1 = int(rng.integers(d0 + 2, 5))
        t_chg = int(rng.integers(36, 76))
        delay[:t_chg] = d0
        delay[t_chg:] = d1
    elif regime == "R03_delay_step_down_skip":
        d0 = int(rng.integers(2, 5))
        d1 = int(rng.integers(0, d0 - 1))
        t_chg = int(rng.integers(36, 76))
        delay[:t_chg] = d0
        delay[t_chg:] = d1
    elif regime == "R05_end_clip_outage_high_delay":
        delay[:] = int(rng.integers(3, 5))
    elif regime == "R13_compound_stress_all_faults":
        if clip_idx % 2 == 0:
            d0, d1 = int(rng.integers(0, 2)), int(rng.integers(3, 5))
        else:
            d0, d1 = int(rng.integers(3, 5)), int(rng.integers(0, 2))
        t_chg = int(rng.integers(38, 74))
        delay[:t_chg] = d0
        delay[t_chg:] = d1
    else:
        delay[:] = int(rng.integers(1, 4))

    src = np.arange(N_STEPS) - delay
    sigma_p_fix = rng.uniform(0.00038, 0.00058)
    sigma_n_fix = math.radians(rng.uniform(0.95, 1.45))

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

    # Multi-frame outages (NaNs)
    if regime == "R04_long_midclip_outage":
        t0 = int(rng.integers(28, 66))
        dur = int(rng.integers(16, 23))
        fix[t0 : t0 + dur] = np.nan
    elif regime == "R05_end_clip_outage_high_delay":
        dur = int(rng.integers(10, 15))
        fix[N_STEPS - dur :] = np.nan
    elif regime == "R07_flex_and_hysteresis_backlash":
        for t0 in (int(rng.integers(24, 42)), int(rng.integers(68, 86))):
            fix[t0 : t0 + int(rng.integers(6, 10))] = np.nan
    elif regime == "R13_compound_stress_all_faults":
        t0 = int(rng.integers(22, 76))
        dur = int(rng.integers(10, 15))
        fix[t0 : t0 + dur] = np.nan
    elif regime != "R01_nominal_table_box_arc":
        t0 = int(rng.integers(25, 85))
        fix[t0 : t0 + int(rng.integers(5, 9))] = np.nan

    # Grossly corrupted detections (oriented normals, no sign ambiguity)
    if regime in ("R06_burst_gross_outliers", "R13_compound_stress_all_faults"):
        n_bursts = int(rng.integers(4, 7)) if regime == "R06_burst_gross_outliers" else int(rng.integers(3, 5))
        for _ in range(n_bursts):
            k = int(rng.integers(6, N_STEPS - 4))
            blen = int(rng.integers(1, 4))
            jump = rng.normal(0.0, 1.0, size=3)
            jump = jump / np.linalg.norm(jump) * rng.uniform(0.020, 0.055)
            ang = math.radians(rng.uniform(18.0, 45.0))
            ax = rng.normal(0.0, 1.0, size=3)
            ax /= np.linalg.norm(ax)
            R_out = Rotation.from_rotvec(ax * ang).as_matrix()
            for j in range(k, min(k + blen, N_STEPS)):
                if np.isfinite(fix[j]).all():
                    fix[j, :3] += jump
                    n_bad = R_out @ fix[j, 3:]
                    n_bad /= np.linalg.norm(n_bad)
                    if np.dot(n_bad, n_true[max(0, src[j])]) > 0.15:
                        fix[j, 3:] = n_bad
    elif regime != "R01_nominal_table_box_arc":
        for _ in range(2):
            k = int(rng.integers(8, N_STEPS - 6))
            if np.isfinite(fix[k]).all():
                jump = rng.normal(0.0, 1.0, size=3)
                jump = jump / np.linalg.norm(jump) * rng.uniform(0.016, 0.038)
                fix[k, :3] += jump

    obs = {"tool": tool, "fix": fix, "box": box.astype(np.float64)}
    truth = {"f": f_true, "n": n_true, "box": box.astype(np.float64), "regime": regime}
    return obs, truth


def evaluate_clip(q, truth):
    arr = np.asarray(q)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        return {"ok": False, "violations": {"invalid_dtype": 1.0}}
    q = arr.astype(np.float64, copy=False)
    f_true = truth["f"]
    n_true = truth["n"]
    box = truth["box"]
    N = len(f_true)

    if q.shape != (N, 6) or not np.isfinite(q).all():
        return {"ok": False, "violations": {"invalid_shape_or_nan": 1.0}}

    violations = {}

    def record_viol(name, val):
        if val > GUARD_TOL:
            violations[name] = max(violations.get(name, 0.0), float(val))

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
    b = np.clip(np.einsum("ij,ij->i", r, z) / np.maximum(d, 1e-12), -1.0, 1.0)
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


def aggregate_metrics(results):
    aim = float(np.mean(np.concatenate([r["aim_deg"] for r in results])))
    rng = float(np.sqrt(np.mean(np.concatenate([r["range_mm"] for r in results]) ** 2)))
    hor = float(np.sqrt(np.mean(np.concatenate([r["horizon_deg"] for r in results]) ** 2)))
    acc = float(np.sqrt(np.mean(np.concatenate([r["acc_norm"] for r in results]) ** 2)))
    plc = float(np.mean(np.concatenate([r["placement"] for r in results])))
    return {"aim": aim, "range": rng, "horizon": hor, "acc": acc, "placement": plc}
