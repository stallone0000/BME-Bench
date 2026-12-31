"""Independent blind reference solver (v2: common-support delay DP + smooth constrained trajectory opt)."""
import math
import numpy as np
from scipy.linalg import solve_banded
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


def _sym_to_full_band(ab_upper):
    N = ab_upper.shape[1]
    ab = np.zeros((5, N), dtype=np.float64)
    ab[0, 2:] = ab_upper[0, 2:]
    ab[1, 1:] = ab_upper[1, 1:]
    ab[2, :] = ab_upper[2, :]
    ab[3, :-1] = ab_upper[1, 1:]
    ab[4, :-2] = ab_upper[0, 2:]
    return ab


def _solve_smooth_1d_banded(y, w, lam2, lam1=0.0):
    N = len(y)
    ab = np.zeros((3, N), dtype=np.float64)
    ab[2, :] = w + 1e-12
    if N >= 3 and lam2 > 0:
        d0 = np.full(N, 6.0)
        d0[0] = d0[-1] = 1.0
        d0[1] = d0[-2] = 5.0
        ab[2, :] += lam2 * d0
        d1 = np.full(N - 1, -4.0)
        d1[0] = d1[-1] = -2.0
        ab[1, 1:] += lam2 * d1
        ab[0, 2:] += lam2 * 1.0
    if N >= 2 and lam1 > 0:
        c0 = np.full(N, 2.0)
        c0[0] = c0[-1] = 1.0
        ab[2, :] += lam1 * c0
        ab[1, 1:] -= lam1 * 1.0
    return solve_banded((2, 2), _sym_to_full_band(ab), w * y)


def _irls_smooth(obs_vals, obs_mask, lam2=35.0, lam1=0.4, delta=0.0022, n_iter=10):
    N, D = obs_vals.shape
    w_base = obs_mask.astype(np.float64)
    if np.sum(w_base) == 0:
        return np.zeros((N, D), dtype=np.float64), np.zeros(N, dtype=bool)
    w = w_base.copy()
    x = np.zeros((N, D), dtype=np.float64)
    for it in range(n_iter):
        for d in range(D):
            x[:, d] = _solve_smooth_1d_banded(obs_vals[:, d], w, lam2=lam2, lam1=lam1)
        res = np.linalg.norm(obs_vals - x, axis=1)
        scale = delta * (2.5 if it < 3 else 1.0)
        new_w = np.where(res <= scale, 1.0, scale / np.maximum(res, 1e-12))
        if it >= 4:
            new_w = np.where(res > 2.8 * delta, 0.0, new_w)
        w = w_base * new_w
    inliers = obs_mask & (np.linalg.norm(obs_vals - x, axis=1) <= 2.8 * delta)
    return x, inliers


def estimate_ring(obs):
    tool = np.asarray(obs["tool"], dtype=np.float64)
    fix = np.asarray(obs["fix"], dtype=np.float64)
    N = len(tool)

    f_tool = tool[:, :3, 3] + 0.033 * tool[:, :3, 2]
    n_tool = tool[:, :3, 1].copy()
    n_tool /= np.maximum(np.linalg.norm(n_tool, axis=1, keepdims=True), 1e-12)

    valid = np.isfinite(fix).all(axis=1)
    is_repeat = np.zeros(N, dtype=bool)
    for i in range(1, N):
        if valid[i] and valid[i - 1] and np.linalg.norm(fix[i, :3] - fix[i - 1, :3]) < 1e-9:
            is_repeat[i] = True
    clean_valid = valid & (~is_repeat)

    if N < 12 or np.sum(clean_valid) < 6:
        out = np.hstack([f_tool, n_tool])
        if np.any(valid):
            b0 = np.nanmedian(fix[valid, :3] - f_tool[valid], axis=0)
            out[:, :3] = f_tool + b0
        out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
        out[:, 5] = np.clip(out[:, 5], -0.999, 0.999)
        out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
        return out

    # Delay & at-most-1 change-point estimation using multi-scale Huber position-residual
    # Comparing (fix[i] - f_tool[i-d]) against a smooth bias curve b_d(t) gives 10x SNR over lag-1 velocity!
    # First fit a robust smooth bias b_d(t) for each constant delay d on common support i >= 4
    res_mat = np.zeros((5, N), dtype=np.float64)
    delta_res = 0.0028
    # Use long-lag (4, 8, 12) + local-detrended residual cost on common support i >= 16
    for d in range(5):
        # Compute diff_d[i] = fix[i,:3] - f_tool[i-d] for valid i >= 4
        m_d = clean_valid.copy()
        m_d[:4] = False
        diff_d = np.zeros((N, 3), dtype=np.float64)
        idx = np.where(m_d)[0]
        diff_d[idx] = fix[idx, :3] - f_tool[idx - d]
        # Very smooth bias fit (lam2 = 400 -> cannot absorb v*(d-d_true) motion!)
        b_d, _ = _irls_smooth(diff_d, m_d, lam2=400.0, lam1=2.0, delta=0.0035, n_iter=6)
        err_d = np.linalg.norm(diff_d - b_d, axis=1)
        h_d = np.where(err_d <= delta_res, 0.5 * err_d**2, delta_res * (err_d - 0.5 * delta_res))
        res_mat[d] = np.where(m_d, h_d, 0.0)

    # Now evaluate constant delays AND 1-change-point splits (re-fitting separate smooth biases on left/right only for top candidates)
    # Fast exact prefix sum on per-delay long-lag increment cost (lags 4, 8, 12) to shortlist (d0, d1, t_chg)
    inc_cost = np.zeros((5, N), dtype=np.float64)
    for i in range(12, N):
        if not clean_valid[i]:
            continue
        lags = [lag for lag in (3, 6, 10) if clean_valid[i - lag]]
        if not lags:
            continue
        for d in range(5):
            c_acc = 0.0
            for lag in lags:
                err = float(np.linalg.norm((fix[i, :3] - fix[i - lag, :3]) - (f_tool[i - d] - f_tool[i - lag - d])))
                c_acc += 0.5 * err**2 if err <= delta_res else delta_res * (err - 0.5 * delta_res)
            inc_cost[d, i] = c_acc / len(lags)

    pref = np.zeros((5, N + 1), dtype=np.float64)
    pref[:, 1:] = np.cumsum(inc_cost, axis=1)

    # Score all 5 constant delays accurately via smooth-bias Huber residual
    best_cfg = (0, 0, N)
    best_score = float("inf")
    for d0 in range(5):
        sc = float(np.sum(res_mat[d0]))
        if sc < best_score:
            best_score = sc
            best_cfg = (d0, d0, N)

    # Find top candidate 1-changepoint splits from prefix-sum DP, then score accurately with joint bias fit
    split_cands = []
    for t_chg in range(20, N - 18, 2):
        for d0 in range(5):
            cl = pref[d0, t_chg]
            for d1 in range(5):
                if d1 == d0:
                    continue
                split_cands.append((cl + (pref[d1, N] - pref[d1, t_chg]), d0, d1, t_chg))
    split_cands.sort(key=lambda x: x[0])

    # Verify top 8 distinct (d0, d1) split candidates with smooth-bias Huber score
    seen_pairs = set()
    chg_penalty = 2.5e-5
    for _, d0, d1, t_chg in split_cands[:40]:
        if (d0, d1) in seen_pairs:
            continue
        seen_pairs.add((d0, d1))
        # Refine t_chg around this window
        for tc in range(max(16, t_chg - 6), min(N - 14, t_chg + 7), 2):
            m_d = clean_valid.copy()
            m_d[:4] = False
            diff_d = np.zeros((N, 3), dtype=np.float64)
            for i in range(4, N):
                if m_d[i]:
                    dd = d0 if i < tc else d1
                    diff_d[i] = fix[i, :3] - f_tool[i - dd]
            b_d, _ = _irls_smooth(diff_d, m_d, lam2=400.0, lam1=2.0, delta=0.0035, n_iter=5)
            err_d = np.linalg.norm(diff_d - b_d, axis=1)
            h_d = np.where(err_d <= delta_res, 0.5 * err_d**2, delta_res * (err_d - 0.5 * delta_res))
            sc = float(np.sum(np.where(m_d, h_d, 0.0))) + chg_penalty
            if sc < best_score:
                best_score = sc
                best_cfg = (d0, d1, tc)
        if len(seen_pairs) >= 6:
            break

    d0, d1, t_chg = best_cfg
    delay_est = np.empty(N, dtype=int)
    delay_est[:t_chg] = d0
    delay_est[t_chg:] = d1

    src_p = np.zeros((N, 3), dtype=np.float64)
    src_n = np.zeros((N, 3), dtype=np.float64)
    src_cnt = np.zeros(N, dtype=np.float64)
    for i in range(N):
        if not clean_valid[i]:
            continue
        # Ignore 1 frame right at t_chg if delay jumped, to avoid mixed transition artifact
        if d0 != d1 and abs(i - t_chg) <= 1:
            continue
        s = i - delay_est[i]
        if 0 <= s < N:
            src_p[s] += fix[i, :3]
            src_n[s] += fix[i, 3:]
            src_cnt[s] += 1.0
    src_mask = src_cnt > 0
    src_p[src_mask] /= src_cnt[src_mask, None]
    src_n[src_mask] /= np.maximum(np.linalg.norm(src_n[src_mask], axis=1, keepdims=True), 1e-12)

    b_obs_p = np.zeros((N, 3), dtype=np.float64)
    b_obs_p[src_mask] = src_p[src_mask] - f_tool[src_mask]
    b_hat_p, inlier_p = _irls_smooth(b_obs_p, src_mask, lam2=25.0, lam1=0.2, delta=0.0020, n_iter=10)

    w_fix = np.where(inlier_p, 1.0, 0.0)
    w_tb = np.where(inlier_p, 0.15, 0.90)
    y_comb = (w_fix[:, None] * src_p + w_tb[:, None] * (f_tool + b_hat_p)) / (w_fix + w_tb)[:, None]
    f_hat = np.zeros((N, 3), dtype=np.float64)
    for d in range(3):
        f_hat[:, d] = _solve_smooth_1d_banded(y_comb[:, d], w_fix + w_tb, lam2=1.2, lam1=0.0)

    b_obs_n = np.zeros((N, 3), dtype=np.float64)
    b_obs_n[src_mask] = src_n[src_mask] - n_tool[src_mask]
    b_hat_n, inlier_n = _irls_smooth(b_obs_n, src_mask, lam2=45.0, lam1=0.5, delta=0.08, n_iter=10)
    inlier_n = inlier_n & inlier_p
    w_fix_n = np.where(inlier_n, 1.0, 0.0)
    w_tb_n = np.where(inlier_n, 0.25, 1.0)
    y_comb_n = (w_fix_n[:, None] * src_n + w_tb_n[:, None] * (n_tool + b_hat_n)) / (w_fix_n + w_tb_n)[:, None]
    n_hat = np.zeros((N, 3), dtype=np.float64)
    for d in range(3):
        n_hat[:, d] = _solve_smooth_1d_banded(y_comb_n[:, d], w_fix_n + w_tb_n, lam2=6.0, lam1=0.0)
    n_hat /= np.maximum(np.linalg.norm(n_hat, axis=1, keepdims=True), 1e-12)
    n_hat[:, 2] = np.clip(n_hat[:, 2], -0.999, 0.999)
    n_hat /= np.linalg.norm(n_hat, axis=1, keepdims=True)
    return np.hstack([f_hat, n_hat])


def _ik_batch(p_cam, z_cam):
    z_cam = z_cam / np.linalg.norm(z_cam, axis=-1, keepdims=True)
    z_w = np.array([0.0, 0.0, 1.0])
    x_cam = np.cross(z_w[None, :], z_cam)
    x_cam /= np.linalg.norm(x_cam, axis=-1, keepdims=True)
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= np.linalg.norm(y_cam, axis=-1, keepdims=True)
    R_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    t_w = p_cam - 0.045 * z_cam
    R_b_inv = BASE_INV[:3, :3]
    t_loc = (t_w - T_BASE[None, :]) @ R_b_inv.T
    R_loc = np.einsum("ij,njk->nik", R_b_inv, R_cam)
    q2 = np.linalg.norm(t_loc, axis=1)
    u = t_loc / np.maximum(q2[:, None], 1e-12)
    q1 = np.arcsin(np.clip(-u[:, 1], -1.0, 1.0))
    q0 = np.arctan2(u[:, 0], u[:, 2])
    R_shaft = Rotation.from_euler("YX", np.column_stack([q0, q1])).as_matrix()
    R_wrist = np.einsum("nji,njk->nik", R_shaft, R_loc)
    eul = Rotation.from_matrix(R_wrist).as_euler("ZYX")
    q = np.column_stack([q0, q1, q2, eul[:, 0], eul[:, 1], eul[:, 2]])
    for col in (0, 3):
        prev = HOME[col]
        for i in range(len(q)):
            diff = q[i, col] - prev
            q[i, col] -= 2 * math.pi * round(diff / (2 * math.pi))
            prev = q[i, col]
    return q


def _project_u_feasible(f_i, u_i, box, branch="top", margin=0.0025):
    u = u_i / np.linalg.norm(u_i)
    b0 = box[0] - margin
    b1 = box[1] + margin
    min_pz = 0.018 + margin
    min_zy = 0.35 + 0.006
    max_q2 = 0.24 - 0.0020

    for _ in range(14):
        min_uz = (min_pz - f_i[2]) / 0.110
        if u[2] < min_uz:
            u[2] = min(min_uz, 0.90)
            xy_n = math.hypot(u[0], u[1])
            rem = math.sqrt(max(1e-6, 1.0 - u[2]**2))
            if xy_n > 1e-9:
                u[0] *= rem / xy_n
                u[1] *= rem / xy_n
            else:
                u[0], u[1] = 0.0, -rem
        if u[1] > -min_zy:
            u[1] = -min_zy
            xz_n = math.hypot(u[0], u[2])
            rem = math.sqrt(max(1e-6, 1.0 - u[1]**2))
            if xz_n > 1e-9:
                u[0] *= rem / xz_n
                u[2] *= rem / xz_n
            else:
                u[0], u[2] = 0.0, rem
        w_vec = (f_i + 0.155 * u) - T_BASE
        q2 = float(np.linalg.norm(w_vec))
        if q2 > max_q2:
            dir_b = T_BASE - f_i
            dir_b /= np.linalg.norm(dir_b)
            lo, hi = 0.0, 1.0
            for _b in range(10):
                mid = 0.5 * (lo + hi)
                u_t = (1.0 - mid) * u + mid * dir_b
                u_t /= np.linalg.norm(u_t)
                if np.linalg.norm((f_i + 0.155 * u_t) - T_BASE) <= max_q2:
                    hi = mid
                else:
                    lo = mid
            u = (1.0 - hi) * u + hi * dir_b
            u /= np.linalg.norm(u)
        p = f_i + 0.110 * u
        if np.all((p > b0) & (p < b1)):
            p_cand = p.copy()
            if branch == "top":
                p_cand[2] = b1[2]
            elif branch == "left":
                p_cand[0] = b0[0]
            elif branch == "right":
                p_cand[0] = b1[0]
            elif branch == "back":
                p_cand[1] = b0[1]
            else:
                pen = np.array([p[0] - b0[0], b1[0] - p[0], p[1] - b0[1], b1[1] - p[1], p[2] - b0[2], b1[2] - p[2]])
                k = int(np.argmin(pen))
                ax, hi_side = k // 2, k % 2
                p_cand[ax] = b1[ax] if hi_side else b0[ax]
            u_new = p_cand - f_i
            u = u_new / np.linalg.norm(u_new)
        else:
            break
    return u


def _evaluate_q_fast(q, f_hat, n_hat, box):
    N = len(q)
    q_ext = np.vstack([HOME[None, :], HOME[None, :], q])
    dq = np.diff(q_ext[1:], axis=0)
    ddq = np.diff(q_ext, n=2, axis=0)

    shaft = Rotation.from_euler("YX", q[:, :2]).as_matrix()
    wrist = Rotation.from_euler("ZYX", q[:, 3:]).as_matrix()
    T_loc = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    T_loc[:, :3, :3] = shaft @ wrist
    T_loc[:, :3, 3] = shaft[:, :, 2] * q[:, 2, None]
    T_w = BASE @ T_loc
    T_c = T_w @ PICKUP
    p = T_c[:, :3, 3]
    z = T_c[:, :3, 2]
    x = T_c[:, :3, 0]

    r = f_hat - p
    d = np.linalg.norm(r, axis=1)
    b = np.clip(np.einsum("ij,ij->i", r, z) / d, -1.0, 1.0)
    a = np.abs(x[:, 2])
    e = d - 0.110
    L = np.linalg.norm(T_w[:, :3, 3] - (f_hat + 0.155 * n_hat), axis=1)
    O = (1.0 - b) + 0.5 * a

    def hub(s, t):
        as_ = np.abs(s)
        return np.where(as_ <= t, 0.5 * s**2, t * (as_ - 0.5 * t))

    plac = float(np.mean(1000.0 * (15.0 * hub(L, 0.010) + 30.0 * hub(O, 0.170) + 25.0 * hub(e, 0.020))))
    acc_rms = float(np.sqrt(np.mean((ddq / ACC[None, :]) ** 2)))
    aim_mean = float(np.mean(np.degrees(np.arccos(b))))

    q_prev = np.vstack([HOME[None, :], q[:-1]])
    max_viol = max(
        0.0,
        float(np.max(LB[None, :] - q)),
        float(np.max(q - UB[None, :])),
        float(np.max(np.abs(dq / STEP[None, :]) - 1.0)),
        float(np.max(np.abs(ddq / ACC[None, :]) - 1.0)),
    )
    for s in (0.25, 0.5, 0.75, 1.0):
        qs = (1.0 - s) * q_prev + s * q
        sh = Rotation.from_euler("YX", qs[:, :2]).as_matrix()
        wr = Rotation.from_euler("ZYX", qs[:, 3:]).as_matrix()
        Tl = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
        Tl[:, :3, :3] = sh @ wr
        Tl[:, :3, 3] = sh[:, :, 2] * qs[:, 2, None]
        Tc = (BASE @ Tl) @ PICKUP
        ps = Tc[:, :3, 3]
        zs = Tc[:, :3, 2]
        gap = np.max(np.maximum(box[0] - ps, ps - box[1]), axis=1)
        max_viol = max(max_viol, float(np.max(-gap)), float(np.max(0.018 - ps[:, 2])), float(np.max(0.35 - zs[:, 1])))
    return plac, acc_rms, aim_mean, max_viol


def solve_joints_ref(costs, obs):
    N = len(costs)
    f_hat = np.array([c.T_target[:3, 3] for c in costs], dtype=np.float64)
    n_hat = np.array([c.T_target[:3, 1] for c in costs], dtype=np.float64)
    n_hat /= np.linalg.norm(n_hat, axis=1, keepdims=True)
    box = np.asarray(obs["box"], dtype=np.float64)
    u_home = np.array([0.0, -math.sqrt(0.75), 0.5])

    best_q = None
    best_score = float("inf")

    for branch in ("top", "left", "right", "back"):
        # Smooth spherical detour on u[i] with gradually increasing smoothness so entry/exit
        # around the box is C^2 smooth (no acceleration spike!) while staying strictly feasible!
        u_path = np.zeros((N, 3), dtype=np.float64)
        for i in range(N):
            u_path[i] = _project_u_feasible(f_hat[i], n_hat[i], box, branch=branch, margin=0.0025)

        # Iterative smooth-and-push: preserve pushed-out clearance while smoothing free frames around obstacles!
        active_mask = np.linalg.norm(u_path - n_hat, axis=1) > 1e-4
        w_data = np.where(active_mask, 2.5, 0.35)
        for lam_u in (35.0, 22.0, 14.0):
            u_sm = np.zeros_like(u_path)
            for d in range(3):
                y_ext = np.concatenate([[u_home[d], u_home[d]], u_path[:, d]])
                w_ext = np.concatenate([[500.0, 500.0], w_data])
                u_sm[:, d] = _solve_smooth_1d_banded(y_ext, w_ext, lam2=lam_u, lam1=0.0)[2:]
            u_sm /= np.linalg.norm(u_sm, axis=1, keepdims=True)
            for i in range(N):
                u_path[i] = _project_u_feasible(f_hat[i], u_sm[i], box, branch=branch, margin=0.0025)
            # Re-smooth with high weight on newly projected points so corners round smoothly
            active_mask = active_mask | (np.linalg.norm(u_path - u_sm, axis=1) > 1e-4)
            w_data = np.where(active_mask, 6.0, 0.5)

        # One final smooth pass on u_path keeping box/floor/zy/q2 AND ACC/STEP feasible
        local_margin = np.full(N, 0.0024, dtype=np.float64)
        for _pass in range(10):
            q = _ik_batch(f_hat + 0.110 * u_path, -u_path)
            q_prev = np.vstack([HOME[None, :], q[:-1]])
            bad_frames = np.zeros(N, dtype=bool)
            for s in (0.25, 0.5, 0.75, 1.0):
                qs = (1.0 - s) * q_prev + s * q
                sh = Rotation.from_euler("YX", qs[:, :2]).as_matrix()
                wr = Rotation.from_euler("ZYX", qs[:, 3:]).as_matrix()
                Tl = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
                Tl[:, :3, :3] = sh @ wr
                Tl[:, :3, 3] = sh[:, :, 2] * qs[:, 2, None]
                Tc = (BASE @ Tl) @ PICKUP
                ps = Tc[:, :3, 3]
                zs = Tc[:, :3, 2]
                gap = np.max(np.maximum(box[0] - ps, ps - box[1]), axis=1)
                bad_frames |= (gap < 0.0005) | (ps[:, 2] < 0.0185) | (zs[:, 1] < 0.352)
            q_ext = np.vstack([HOME[None, :], HOME[None, :], q])
            dq = np.diff(q_ext[1:], axis=0) / STEP[None, :]
            ddq = np.diff(q_ext, n=2, axis=0) / ACC[None, :]
            dyn_bad = (np.max(np.abs(dq), axis=1) > 0.94) | (np.max(np.abs(ddq), axis=1) > 0.92)
            if not np.any(bad_frames) and not np.any(dyn_bad):
                break
            if np.any(bad_frames):
                for k in np.where(bad_frames)[0]:
                    for j in range(max(0, k - 2), min(N, k + 3)):
                        local_margin[j] = min(0.014, local_margin[j] + 0.0018)
            # Smooth u_path strongly across dyn_bad neighborhoods (expanding window +/- 4)
            dyn_zone = dyn_bad.copy()
            for k in np.where(dyn_bad)[0]:
                dyn_zone[max(0, k - 4) : min(N, k + 5)] = True
            u_sm = np.zeros_like(u_path)
            w_u = np.where(bad_frames, 4.0, np.where(dyn_zone, 0.03, 0.35))
            for d in range(3):
                y_ext = np.concatenate([[u_home[d], u_home[d]], u_path[:, d]])
                w_ext = np.concatenate([[800.0, 800.0], w_u])
                u_sm[:, d] = _solve_smooth_1d_banded(y_ext, w_ext, lam2=45.0, lam1=0.0)[2:]
            u_sm /= np.linalg.norm(u_sm, axis=1, keepdims=True)
            for i in range(N):
                u_path[i] = _project_u_feasible(f_hat[i], u_sm[i], box, branch=branch, margin=float(local_margin[i]))

        q = _ik_batch(f_hat + 0.110 * u_path, -u_path)
        # If minor ACC/STEP violation remains on any joint, apply targeted banded joint-space smoothing (preserving horizon via re-leveling if needed)
        for _qs in range(4):
            q_ext = np.vstack([HOME[None, :], HOME[None, :], q])
            dq = np.diff(q_ext[1:], axis=0) / STEP[None, :]
            ddq = np.diff(q_ext, n=2, axis=0) / ACC[None, :]
            bad_j = (np.max(np.abs(dq), axis=0) > 0.98) | (np.max(np.abs(ddq), axis=0) > 0.98)
            if not np.any(bad_j):
                break
            q_try = q.copy()
            for j in range(6):
                if bad_j[j]:
                    bad_t = (np.abs(dq[:, j]) > 0.92) | (np.abs(ddq[:, j]) > 0.92)
                    zone = bad_t.copy()
                    for k in np.where(bad_t)[0]:
                        zone[max(0, k - 3) : min(N, k + 4)] = True
                    w_t = np.where(zone, 0.15, 2.0)
                    y_ext = np.concatenate([[HOME[j], HOME[j]], q[:, j]])
                    w_ext = np.concatenate([[1e4, 1e4], w_t])
                    q_try[:, j] = _solve_smooth_1d_banded(y_ext, w_ext, lam2=8.0, lam1=0.0)[2:]
            q_try = np.clip(q_try, LB[None, :] + 1e-5, UB[None, :] - 1e-5)
            _, _, _, mv_new = _evaluate_q_fast(q_try, f_hat, n_hat, box)
            _, _, _, mv_old = _evaluate_q_fast(q, f_hat, n_hat, box)
            if mv_new < mv_old:
                q = q_try
            else:
                break

        plac, acc_rms, aim_m, max_viol = _evaluate_q_fast(q, f_hat, n_hat, box)
        score = plac + 4.0 * max(0.0, acc_rms - 0.25) + 5000.0 * max(0.0, max_viol)
        if score < best_score:
            best_score = score
            best_q = q

    return best_q
