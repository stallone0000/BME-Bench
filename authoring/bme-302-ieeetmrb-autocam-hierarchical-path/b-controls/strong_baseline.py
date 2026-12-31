"""Strong competent baseline control (constant delay + robust fix interp + reactive 1-step/2-step IK)."""
import math
import numpy as np
from scipy.signal import savgol_filter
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
T_BASE = BASE[:3, 3].copy()


def estimate_strong_baseline(obs):
    """Competent classical estimator: single global best constant delay + MAD outlier filter
    + constant median tool-bias compensation + Savitzky-Golay smoothing."""
    tool = np.asarray(obs["tool"], dtype=np.float64)
    fix = np.asarray(obs["fix"], dtype=np.float64)
    N = len(tool)

    f_tool = tool[:, :3, 3] + 0.033 * tool[:, :3, 2]
    n_tool = tool[:, :3, 1].copy()
    n_tool /= np.maximum(np.linalg.norm(n_tool, axis=1, keepdims=True), 1e-12)
    valid = np.isfinite(fix).all(axis=1)

    if N < 7 or np.sum(valid) < 4:
        out = np.hstack([f_tool, n_tool])
        out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
        return out

    # Single global constant delay d in {0..4} via median absolute residual of (fix - f_tool)
    best_d = 0
    best_mad = float("inf")
    for d in range(5):
        idx = np.where(valid & (np.arange(N) >= d))[0]
        if len(idx) < 4:
            continue
        diff = fix[idx, :3] - f_tool[idx - d]
        med = np.median(diff, axis=0)
        mad = float(np.median(np.linalg.norm(diff - med[None, :], axis=1)))
        if mad < best_mad:
            best_mad = mad
            best_d = d

    # Shift fix by best_d, reject outliers via MAD, fill gaps with constant-bias tool
    src_p = np.full((N, 3), np.nan, dtype=np.float64)
    src_n = np.full((N, 3), np.nan, dtype=np.float64)
    for i in range(best_d, N):
        if valid[i]:
            src_p[i - best_d] = fix[i, :3]
            src_n[i - best_d] = fix[i, 3:]

    obs_idx = np.where(np.isfinite(src_p).all(axis=1))[0]
    bias_p = np.median(src_p[obs_idx] - f_tool[obs_idx], axis=0)
    bias_n = np.median(src_n[obs_idx] - n_tool[obs_idx], axis=0)

    res = np.linalg.norm((src_p[obs_idx] - f_tool[obs_idx]) - bias_p[None, :], axis=1)
    thr = max(0.004, 3.5 * float(np.median(res)))
    keep = res <= thr
    good_idx = obs_idx[keep]

    f_est = f_tool + bias_p[None, :]
    n_est = n_tool + bias_n[None, :]
    if len(good_idx) >= 2:
        # Linearly interpolate clean fix across short gaps, use bias-corrected tool outside
        f_est[good_idx] = src_p[good_idx]
        n_est[good_idx] = src_n[good_idx]
        # Blend across interior gaps via linear interpolation of residual
        res_good_p = src_p[good_idx] - f_tool[good_idx]
        res_good_n = src_n[good_idx] - n_tool[good_idx]
        t_all = np.arange(N)
        for d in range(3):
            b_interp = np.interp(t_all, good_idx, res_good_p[:, d])
            f_est[:, d] = f_tool[:, d] + b_interp
            bn_interp = np.interp(t_all, good_idx, res_good_n[:, d])
            n_est[:, d] = n_tool[:, d] + bn_interp

    if N >= 9:
        for d in range(3):
            f_est[:, d] = savgol_filter(f_est[:, d], window_length=7, polyorder=2)
            n_est[:, d] = savgol_filter(n_est[:, d], window_length=7, polyorder=2)

    n_est /= np.maximum(np.linalg.norm(n_est, axis=1, keepdims=True), 1e-12)
    n_est[:, 2] = np.clip(n_est[:, 2], -0.999, 0.999)
    n_est /= np.linalg.norm(n_est, axis=1, keepdims=True)
    return np.hstack([f_est, n_est])


def solve_joints_strong_baseline(costs, obs):
    """Competent reactive frame-by-frame damped IK with local box/floor/cone projection
    and strict STEP/ACC clamping (no whole-clip lookahead or global homotopy)."""
    N = len(costs)
    f_hat = np.array([c.T_target[:3, 3] for c in costs], dtype=np.float64)
    n_hat = np.array([c.T_target[:3, 1] for c in costs], dtype=np.float64)
    n_hat /= np.linalg.norm(n_hat, axis=1, keepdims=True)
    box = np.asarray(obs["box"], dtype=np.float64)

    q_out = np.zeros((N, 6), dtype=np.float64)
    q_prev = HOME.copy()
    dq_prev = np.zeros(6, dtype=np.float64)

    for i in range(N):
        f_i = f_hat[i]
        u = n_hat[i].copy()
        # Local reactive projection (minimum penetration face, no lookahead)
        margin = 0.002
        b0, b1 = box[0] - margin, box[1] + margin
        for _ in range(8):
            min_uz = (0.018 + margin - f_i[2]) / 0.110
            if u[2] < min_uz:
                u[2] = min(min_uz, 0.9)
                xy = math.hypot(u[0], u[1])
                rem = math.sqrt(max(1e-6, 1.0 - u[2]**2))
                u[0], u[1] = (u[0] * rem / xy, u[1] * rem / xy) if xy > 1e-9 else (0.0, -rem)
            if u[1] > -(0.35 + 0.005):
                u[1] = -(0.35 + 0.005)
                xz = math.hypot(u[0], u[2])
                rem = math.sqrt(max(1e-6, 1.0 - u[1]**2))
                u[0], u[2] = (u[0] * rem / xz, u[2] * rem / xz) if xz > 1e-9 else (0.0, rem)
            p = f_i + 0.110 * u
            if np.all((p > b0) & (p < b1)):
                pen = np.array([p[0] - b0[0], b1[0] - p[0], p[1] - b0[1], b1[1] - p[1], p[2] - b0[2], b1[2] - p[2]])
                k = int(np.argmin(pen))
                ax, hi = k // 2, k % 2
                p[ax] = b1[ax] if hi else b0[ax]
                u = (p - f_i) / np.linalg.norm(p - f_i)
            else:
                break
        # Exact IK for target (p, -u)
        z_cam = -u / np.linalg.norm(u)
        x_cam = np.cross([0.0, 0.0, 1.0], z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R_cam = np.column_stack([x_cam, y_cam, z_cam])
        t_w = (f_i + 0.110 * u) - 0.045 * z_cam
        t_loc = BASE_INV[:3, :3] @ (t_w - T_BASE)
        R_loc = BASE_INV[:3, :3] @ R_cam
        q2 = min(0.239, float(np.linalg.norm(t_loc)))
        ut = t_loc / max(np.linalg.norm(t_loc), 1e-12)
        q1 = float(math.asin(max(-1.0, min(1.0, -ut[1]))))
        q0 = float(math.atan2(ut[0], ut[2]))
        R_s = Rotation.from_euler("YX", [q0, q1]).as_matrix()
        q3, q4, q5 = Rotation.from_matrix(R_s.T @ R_loc).as_euler("ZYX")
        q_des = np.array([q0, q1, q2, q3, q4, q5], dtype=np.float64)
        for col in (0, 3):
            diff = q_des[col] - q_prev[col]
            q_des[col] -= 2 * math.pi * round(diff / (2 * math.pi))
        q_des = np.clip(q_des, LB + 1e-5, UB - 1e-5)

        # Reactive STEP & ACC clamp (no lookahead!)
        dq_des = q_des - q_prev
        ddq = np.clip(dq_des - dq_prev, -0.98 * ACC, 0.98 * ACC)
        dq = np.clip(dq_prev + ddq, -0.98 * STEP, 0.98 * STEP)
        q_cur = np.clip(q_prev + dq, LB + 1e-5, UB - 1e-5)
        q_out[i] = q_cur
        dq_prev = q_cur - q_prev
        q_prev = q_cur
    return q_out
