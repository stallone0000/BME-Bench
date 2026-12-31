"""Blind calibration harness for Role B hidden regimes.

Tests an independently written principled solver (redescending Tukey IRLS +
joint alternating mix/gain/pi/a+monitor/h*z/rho/tau with monitor-coupled tau
ridge breaking) AND strong-competent baselines against tests/phantom_gen.py
strictly without reading solution/.
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "/tests")
import phantom_gen as pg
from grade import POOLED_LIMITS, WORST_LIMITS, _score_preparation


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _project_gain(g: np.ndarray, lo: float = 0.2, hi: float = 3.5) -> np.ndarray:
    target = float(len(g))
    lam_lo, lam_hi = -10.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lam_lo + lam_hi)
        if float(np.clip(g - mid, lo, hi).sum()) > target:
            lam_lo = mid
        else:
            lam_hi = mid
    return np.clip(g - 0.5 * (lam_lo + lam_hi), lo, hi)


def _huber_weights(r: np.ndarray, delta: float) -> np.ndarray:
    ar = np.abs(r)
    return np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))


def _tukey_weights(r: np.ndarray, c: float) -> np.ndarray:
    u = r / max(c, 1e-6)
    w = np.zeros_like(u)
    m = np.abs(u) < 1.0
    t = 1.0 - u[m] ** 2
    w[m] = t * t
    return w


def _robust_loss_val(r: np.ndarray, delta: float, mode: str) -> np.ndarray:
    if mode == "tukey":
        u = np.minimum(np.abs(r) / max(delta, 1e-6), 1.0)
        return (delta ** 2 / 6.0) * (1.0 - (1.0 - u ** 2) ** 3)
    ar = np.abs(r)
    return np.where(ar <= delta, 0.5 * ar * ar, delta * (ar - 0.5 * delta))


def _init_tau_from_monitor(log_meas: np.ndarray, obs_slot: np.ndarray, D: np.ndarray,
                           width: np.ndarray, monitor: np.ndarray) -> float:
    """Permutation-invariant initial estimate of population tau from monitored sweep pairs."""
    E, F, M = log_meas.shape
    diffs_obs = []
    w0_list = []
    w1_list = []
    for e in range(E):
        for k in range(M // 2):
            if not np.isfinite(monitor[e, k]):
                continue
            j0, j1 = 2 * k, 2 * k + 1
            m0 = obs_slot[e, :, j0]
            m1 = obs_slot[e, :, j1]
            if m0.sum() < 10 or m1.sum() < 10:
                continue
            # Median over slots of y + ln D is invariant to within-block slot permutation
            # when all fibers are sampled similarly; using block median difference cancels a!
            v0 = float(np.median(log_meas[e, m0, j0] + np.log(D[e, m0, j0])))
            v1 = float(np.median(log_meas[e, m1, j1] + np.log(D[e, m1, j1])))
            diffs_obs.append((v1 - v0) - float(monitor[e, k]))
            w0_list.append(float(width[e, j0]))
            w1_list.append(float(width[e, j1]))
    if len(diffs_obs) < 3:
        return 160.0
    diffs_obs = np.asarray(diffs_obs)
    w0 = np.asarray(w0_list)
    w1 = np.asarray(w1_list)
    grid = np.geomspace(20.0, 900.0, 180)
    best_tau, best_loss = 160.0, np.inf
    for t in grid:
        pred = np.log1p(t / w1) - np.log1p(t / w0)
        loss = float(np.sum(_robust_loss_val(diffs_obs - pred, 0.10, "huber")))
        if loss < best_loss:
            best_loss = loss
            best_tau = float(t)
    return best_tau


def _fit_rho_tau_vec(target: np.ndarray, width: np.ndarray, W: np.ndarray, diameter: np.ndarray,
                     rho_init: np.ndarray, tau_init: np.ndarray, reg_tau: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    E, F, M = target.shape
    inv_w = 1.0 / width
    lr = np.log(np.clip(rho_init, 0.5, 180.0))
    lt = np.log(np.clip(tau_init, 15.0, 1200.0))

    Y = target.transpose(1, 0, 2).reshape(F, E * M)
    Wt = W.transpose(1, 0, 2).reshape(F, E * M)
    iw = np.broadcast_to(inv_w[None, :, :], (F, E, M)).reshape(F, E * M)
    w_sum = Wt.sum(axis=1)
    has_obs = w_sum > 1e-8

    for _ in range(8):
        tau = np.exp(lt)[:, None]
        g = tau * iw / (1.0 + tau * iw)
        pred = lr[:, None] + np.log1p(tau * iw)
        res = Y - pred

        s00 = Wt.sum(axis=1) + 1e-9
        s01 = (Wt * g).sum(axis=1)
        s11 = (Wt * g * g).sum(axis=1) + reg_tau
        b0 = (Wt * res).sum(axis=1)
        b1 = (Wt * g * res).sum(axis=1)

        det = s00 * s11 - s01 * s01
        dlr = np.clip((s11 * b0 - s01 * b1) / np.maximum(det, 1e-12), -0.7, 0.7)
        dlt = np.clip((-s01 * b0 + s00 * b1) / np.maximum(det, 1e-12), -0.7, 0.7)
        lr = np.where(has_obs, np.clip(lr + dlr, np.log(0.5), np.log(180.0)), lr)
        lt = np.where(has_obs, np.clip(lt + dlt, np.log(15.0), np.log(1200.0)), lt)

    if not np.all(has_obs) and np.sum(has_obs) >= 3:
        ld = np.log(np.clip(diameter, 1.0, 50.0))
        X = np.column_stack([np.ones(int(has_obs.sum())), ld[has_obs]])
        cr, _, _, _ = np.linalg.lstsq(X, lr[has_obs], rcond=None)
        ct, _, _, _ = np.linalg.lstsq(X, lt[has_obs], rcond=None)
        miss = ~has_obs
        lr[miss] = np.clip(cr[0] + cr[1] * ld[miss], np.log(0.5), np.log(180.0))
        lt[miss] = np.clip(ct[0] + ct[1] * ld[miss], np.log(15.0), np.log(1200.0))

    return np.exp(lr), np.exp(lt)


def _joint_tau_a_ridge_step(Y_fib: np.ndarray, obs_fib: np.ndarray, W: np.ndarray,
                            D: np.ndarray, width: np.ndarray, monitor: np.ndarray,
                            rho: np.ndarray, tau: np.ndarray, a: np.ndarray,
                            h: np.ndarray, z: np.ndarray, use_hz: bool,
                            sigma_eps: float, mode: str, robust_monitor: bool = True):
    """Break the collinearity ridge between population log(tau) and a[e, j] using monitor pairs."""
    E, F, M = Y_fib.shape
    lnD = np.log(D)
    hz = (h[:, :, None] * z[:, None, :]) if use_hz else 0.0
    # Compute monitor-implied residual for a global log-tau multiplier delta:
    # tau' = clip(tau * exp(delta), 15, 1200), rho' adjusted per fiber so mean_j ln(T) unchanged,
    # a'[e, j] adjusted by -delta_mean(e, j) (zero-centered) to preserve fiber residuals!
    base_mon_w = (max(sigma_eps, 0.015) / 0.012) ** 2

    def eval_delta(delta: float):
        t_new = np.clip(tau * np.exp(delta), 15.0, 1200.0)
        d_lt = np.log1p(t_new[None, :, None] / width[:, None, :]) - np.log1p(tau[None, :, None] / width[:, None, :])
        # Mean shift per (e, j) absorbed into a
        w_sum_j = np.maximum(W.sum(axis=1), 1e-12)
        d_a = (W * d_lt).sum(axis=1) / w_sum_j  # (E, M)
        d_a -= d_a.mean(axis=1, keepdims=True)
        a_new = a - d_a
        # Fiber mean shift absorbed into rho
        rem = d_lt - d_a[:, None, :]
        w_sum_f = np.maximum(W.sum(axis=(0, 2)), 1e-12)
        d_lr = (W * rem).sum(axis=(0, 2)) / w_sum_f
        r_new = np.clip(rho * np.exp(-d_lr), 0.5, 180.0)

        # Total objective: fiber WLS + monitor robust loss
        lnT_new = np.log(r_new)[None, :, None] + np.log1p(t_new[None, :, None] / width[:, None, :]) - lnD
        res_f = np.where(obs_fib, Y_fib - (lnT_new + a_new[:, None, :] + hz), 0.0)
        loss_f = 0.5 * float(np.sum(W * res_f * res_f))

        loss_m = 0.0
        for e in range(E):
            avail = np.isfinite(monitor[e])
            if not np.any(avail):
                continue
            r_m = monitor[e, avail] - (a_new[e, 1::2][avail] - a_new[e, 0::2][avail])
            if robust_monitor:
                if mode == "tukey":
                    loss_m += base_mon_w * float(np.sum(_robust_loss_val(r_m, 4.685 * 0.022, "tukey")))
                else:
                    loss_m += base_mon_w * float(np.sum(_robust_loss_val(r_m, 1.345 * 0.022, "huber")))
            else:
                loss_m += 0.5 * base_mon_w * float(np.sum(r_m * r_m))
        return loss_f + loss_m, r_new, t_new, a_new

    # Golden-section / coarse-to-fine 1D search over delta in [-0.6, 0.6]
    grid = np.linspace(-0.4, 0.4, 17)
    best_d = 0.0
    best_val = np.inf
    for d in grid:
        val, _, _, _ = eval_delta(float(d))
        if val < best_val:
            best_val = val
            best_d = float(d)
    # Fine refinement around best_d
    lo, hi = best_d - 0.06, best_d + 0.06
    for _ in range(10):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        v1, _, _, _ = eval_delta(m1)
        v2, _, _, _ = eval_delta(m2)
        if v1 < v2:
            hi = m2
        else:
            lo = m1
    _, r_new, t_new, a_new = eval_delta(0.5 * (lo + hi))
    return r_new, t_new, a_new


def _optimize_epoch_field(bank: np.ndarray, offsets: np.ndarray, pat_e: np.ndarray,
                          target_lnD_e: np.ndarray, W_e: np.ndarray,
                          mix0: np.ndarray, gain0: np.ndarray,
                          maxiter: int = 12, reg_gain: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    F = len(offsets) - 1
    M = pat_e.shape[0]
    mix = mix0.copy()
    gain = gain0.copy()
    cols_m = np.arange(M)
    seg_lens = np.diff(offsets)
    uniform_len = int(seg_lens[0]) if np.all(seg_lens == seg_lens[0]) else -1

    def eval_obj_and_jac(m_vec, g_vec):
        AF = np.tensordot(m_vec, bank, axes=([0], [1]))  # (P, 20)
        gw = g_vec[:, None] * pat_e.T  # (20, M)
        signed = AF @ gw  # (P, M)
        absv = np.abs(signed)

        if uniform_len > 0:
            absv_3 = absv.reshape(F, uniform_len, M)
            loc = np.argmax(absv_3, axis=1)
            arg_v = offsets[:-1, None] + loc
            peak_val = absv_3[np.arange(F)[:, None], loc, cols_m[None, :]]
        else:
            peak_val = np.empty((F, M), dtype=np.float64)
            arg_v = np.empty((F, M), dtype=np.int64)
            for f in range(F):
                s0, s1 = int(offsets[f]), int(offsets[f + 1])
                sub = absv[s0:s1]
                loc_f = np.argmax(sub, axis=0)
                arg_v[f] = s0 + loc_f
                peak_val[f] = sub[loc_f, cols_m]

        D = np.maximum(peak_val, 1e-6)
        lnD = np.log(D)
        res = lnD - target_lnD_e
        loss = 0.5 * float(np.sum(W_e * res * res)) + 0.5 * reg_gain * float(np.sum((g_vec - 1.0) ** 2))

        sgn = np.sign(signed[arg_v, cols_m[None, :]])
        active = (peak_val > 1e-6).astype(np.float64) * sgn / D

        J_mix = np.empty((F, M, 4), dtype=np.float64)
        for b in range(4):
            tmp = bank[:, b, :] @ gw
            J_mix[:, :, b] = active * tmp[arg_v, cols_m[None, :]]

        AF_star = AF[arg_v.ravel()].reshape(F, M, 20)
        J_gain = (active[:, :, None] * AF_star) * pat_e[None, :, :]

        J = np.concatenate([J_mix, J_gain], axis=2).reshape(F * M, 24)
        return loss, res.ravel(), J

    loss, res, J = eval_obj_and_jac(mix, gain)
    w_flat = W_e.ravel()
    damp = 1e-2
    C_eq = np.zeros((2, 24), dtype=np.float64)
    C_eq[0, :4] = 1.0
    C_eq[1, 4:] = 1.0
    Z2 = np.zeros((2, 2), dtype=np.float64)

    for _ in range(maxiter):
        Jw = J * w_flat[:, None]
        H = J.T @ Jw
        g_grad = Jw.T @ res
        if reg_gain > 0.0:
            H[4:, 4:] += reg_gain * np.eye(20)
            g_grad[4:] += reg_gain * (gain - 1.0)

        # Correct KKT projected-gradient active-set check on simplex & box-hyperplane
        int_m = mix > 1e-12
        lam_m = float(g_grad[:4][int_m].mean()) if np.any(int_m) else float(g_grad[:4].mean())
        active_lo_m = (mix <= 1e-12) & ((g_grad[:4] - lam_m) > 0.0)

        int_g = (gain > 0.2 + 1e-12) & (gain < 3.5 - 1e-12)
        lam_g = float(g_grad[4:][int_g].mean()) if np.any(int_g) else float(g_grad[4:].mean())
        active_lo_g = (gain <= 0.2 + 1e-12) & ((g_grad[4:] - lam_g) > 0.0)
        active_hi_g = (gain >= 3.5 - 1e-12) & ((g_grad[4:] - lam_g) < 0.0)

        pinned = np.concatenate([active_lo_m, active_lo_g | active_hi_g])
        free = ~pinned
        if int(free[:4].sum()) < 2:
            free[:4] = True
        if int(free[4:].sum()) < 2:
            free[4:] = True

        idx_f = np.where(free)[0]
        nf = len(idx_f)
        Hf = H[np.ix_(idx_f, idx_f)] + damp * np.eye(nf)
        Cf = C_eq[:, idx_f]
        KKT = np.block([[Hf, Cf.T], [Cf, Z2]])
        rhs = np.concatenate([-g_grad[idx_f], np.zeros(2)])
        try:
            sol = np.linalg.solve(KKT, rhs)
        except np.linalg.LinAlgError:
            damp = min(damp * 10.0, 1e4)
            continue

        dx = np.zeros(24, dtype=np.float64)
        dx[idx_f] = sol[:nf]
        if float(np.linalg.norm(dx)) < 1e-7:
            break

        accepted = False
        step = 1.0
        for _ in range(8):
            m_try = _project_simplex(mix + step * dx[:4])
            g_try = _project_gain(gain + step * dx[4:])
            loss_try, res_try, J_try = eval_obj_and_jac(m_try, g_try)
            if loss_try < loss:
                mix, gain, loss, res, J = m_try, g_try, loss_try, res_try, J_try
                damp = max(damp * 0.4, 1e-6)
                accepted = True
                break
            step *= 0.5
        if not accepted:
            damp = min(damp * 5.0, 1e4)
            if damp >= 1e4:
                break

    return mix, gain


def _update_a_with_monitor(R_e: np.ndarray, W_e: np.ndarray, mon_e: np.ndarray,
                           a_prev: np.ndarray, sigma_eps: float, mode: str,
                           use_monitor: bool = True, robust_monitor: bool = True) -> np.ndarray:
    F, M = R_e.shape
    w_j = W_e.sum(axis=0)
    r_j = np.where(w_j > 1e-12, (W_e * R_e).sum(axis=0) / np.maximum(w_j, 1e-12), 0.0)
    a = r_j.copy()

    if use_monitor:
        n_pairs = M // 2
        avail = np.isfinite(mon_e)
        base_mon_w = (max(sigma_eps, 0.015) / 0.012) ** 2
        a_cur = r_j.copy()
        a_cur -= a_cur.mean()
        for _ in range(3 if robust_monitor else 1):
            a_new = a.copy()
            for k in range(n_pairs):
                if not avail[k]:
                    continue
                i0, i1 = 2 * k, 2 * k + 1
                diff_r = mon_e[k] - (a_cur[i1] - a_cur[i0])
                if robust_monitor:
                    if mode == "tukey":
                        wm = base_mon_w * float(_tukey_weights(np.array([diff_r]), 4.685 * 0.022)[0])
                    else:
                        wm = base_mon_w * float(_huber_weights(np.array([diff_r]), 1.345 * 0.022)[0])
                else:
                    wm = base_mon_w
                w0 = float(w_j[i0]) + 1e-8
                w1 = float(w_j[i1]) + 1e-8
                det = w0 * w1 + wm * (w0 + w1)
                rhs0 = w0 * r_j[i0] - wm * mon_e[k]
                rhs1 = w1 * r_j[i1] + wm * mon_e[k]
                a_new[i0] = ((w1 + wm) * rhs0 + wm * rhs1) / det
                a_new[i1] = (wm * rhs0 + (w0 + wm) * rhs1) / det
            a_new -= a_new.mean()
            a_cur = a_new
        a = a_cur
    else:
        a -= a.mean()
    return a


def _update_hz(U_e: np.ndarray, W_e: np.ndarray, h_prev: np.ndarray, z_prev: np.ndarray, n_inner: int = 4):
    F, M = U_e.shape
    h = h_prev.copy()
    z = z_prev.copy()
    if np.linalg.norm(h) < 1e-8 or np.linalg.norm(z) < 1e-8:
        U_clip = np.where(W_e > 0, np.clip(U_e, -0.5, 0.5), 0.0)
        U_clip -= U_clip.mean(axis=0, keepdims=True)
        U_clip -= U_clip.mean(axis=1, keepdims=True)
        u, s, vt = np.linalg.svd(U_clip, full_matrices=False)
        h = u[:, 0]
        h -= h.mean()
        nh = np.sqrt(np.mean(h * h)) + 1e-12
        h /= nh
        z = s[0] * nh * vt[0]
        z -= z.mean()

    reg = 1e-4
    for _ in range(n_inner):
        denom_h = (W_e * (z[None, :] ** 2)).sum(axis=1) + reg
        num_h = (W_e * U_e * z[None, :]).sum(axis=1)
        inv_dh = 1.0 / denom_h
        lam_h = (num_h * inv_dh).sum() / inv_dh.sum()
        h = (num_h - lam_h) * inv_dh
        h -= h.mean()
        nh = float(np.sqrt(np.mean(h * h)))
        if nh < 1e-10:
            return np.zeros(F), np.zeros(M)
        h /= nh

        denom_z = (W_e * (h[:, None] ** 2)).sum(axis=0) + reg
        num_z = (W_e * U_e * h[:, None]).sum(axis=0)
        inv_dz = 1.0 / denom_z
        lam_z = (num_z * inv_dz).sum() / inv_dz.sum()
        z = (num_z - lam_z) * inv_dz
        z -= z.mean()
    return h, z


def solve_study(bank: np.ndarray, offsets: np.ndarray, study: dict, variant: str = "principled"):
    meas = study["measured"]
    E, F, M = meas.shape
    width = study["width"]
    pattern = study["pattern"]
    pool = study["pool"]
    monitor = study["monitor"]
    diameter = study["diameter"]

    log_meas = np.where(np.isfinite(meas) & (meas > 0), np.log(np.where(np.isfinite(meas) & (meas > 0), meas, 1.0)), np.nan)
    obs_slot = np.isfinite(log_meas)

    mix = np.full((E, 4), 0.25, dtype=np.float64)
    gain = np.ones((E, 20), dtype=np.float64)
    a = np.zeros((E, M), dtype=np.float64)
    h = np.zeros((E, F), dtype=np.float64)
    z = np.zeros((E, M), dtype=np.float64)

    n_blocks = M // 24 if (M % 24 == 0 and M >= 24) else 1
    pi = np.tile(np.arange(F, dtype=np.int64), (E, n_blocks, 1))
    pool_ids = np.unique(pool)
    pool_members = [np.where(pool == p)[0] for p in pool_ids]

    D = pg.drives_ref(bank, offsets, mix, gain, pattern)

    # 0. Monitor-anchored initial population tau (breaks a <-> tau ridge immediately!)
    tau0 = _init_tau_from_monitor(log_meas, obs_slot, D, width, monitor) if variant != "no_monitor" else 160.0
    tau = np.full(F, tau0, dtype=np.float64)

    # Warm-start on verified block 0 (pi = id): multi-start mix[e] over 4 corners + uniform using double-centered residuals
    b0_end = min(24, M)
    obs_b0 = obs_slot[:, :, :b0_end]
    y_b0 = np.where(obs_b0, log_meas[:, :, :b0_end], 0.0)
    sd_b0 = np.log1p(tau[None, :, None] / width[:, None, :b0_end])

    cand_mixes = [
        np.array([0.25, 0.25, 0.25, 0.25]),
        np.array([0.85, 0.05, 0.05, 0.05]),
        np.array([0.05, 0.85, 0.05, 0.05]),
        np.array([0.05, 0.05, 0.85, 0.05]),
        np.array([0.05, 0.05, 0.05, 0.85]),
    ]
    for e in range(E):
        ye = y_b0[e] - sd_b0[e]
        oe = obs_b0[e]
        best_m, best_loss = cand_mixes[0], np.inf
        for cm in cand_mixes:
            Dc = pg.drives_ref(bank, offsets, cm[None, :], np.ones((1, 20)), pattern[e : e + 1, :b0_end])[0]
            R = np.where(oe, ye + np.log(Dc), np.nan)
            # Double-center via nanmedian to eliminate rho[f] and a[e, j]
            with np.errstate(all="ignore"):
                rf = np.nanmedian(R, axis=1, keepdims=True)
                R1 = R - np.where(np.isfinite(rf), rf, 0.0)
                rj = np.nanmedian(R1, axis=0, keepdims=True)
                R2 = R1 - np.where(np.isfinite(rj), rj, 0.0)
            vals = R2[oe]
            loss = float(np.mean(_robust_loss_val(vals, 0.25, "huber"))) if vals.size else np.inf
            if loss < best_loss:
                best_loss = loss
                best_m = cm.copy()
        mix[e] = best_m

    D = pg.drives_ref(bank, offsets, mix, gain, pattern)
    # Initial rho from block 0 after subtracting sd_b0
    tmp_r0 = y_b0 + np.log(D[:, :, :b0_end]) - sd_b0
    rho = np.full(F, 20.0, dtype=np.float64)
    for f in range(F):
        vals = tmp_r0[:, f, :][obs_b0[:, f, :]]
        if vals.size > 0:
            rho[f] = float(np.clip(np.exp(np.median(vals)), 0.5, 180.0))

    # Block-0 warm start with gentle gain regularization
    for _ in range(4):
        lnT_b0 = np.log(rho)[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :b0_end])
        for e in range(E):
            res_a = np.where(obs_b0[e], y_b0[e] - (lnT_b0[e] - np.log(D[e, :, :b0_end])), 0.0)
            for j in range(b0_end):
                m = obs_b0[e, :, j]
                if np.any(m):
                    a[e, j] = float(np.median(res_a[m, j]))
            a[e, :b0_end] -= a[e, :b0_end].mean()
            res_b0 = np.where(obs_b0[e], y_b0[e] - (lnT_b0[e] - np.log(D[e, :, :b0_end]) + a[e, None, :b0_end]), 0.0)
            W_b0 = obs_b0[e].astype(np.float64) * _huber_weights(res_b0, 0.20)
            tgt_lnD = lnT_b0[e] + a[e, None, :b0_end] - y_b0[e]
            mix[e], gain[e] = _optimize_epoch_field(
                bank, offsets, pattern[e, :b0_end], tgt_lnD, W_b0, mix[e], gain[e],
                maxiter=12, reg_gain=12.0,
            )
        D = pg.drives_ref(bank, offsets, mix, gain, pattern)
        t_b0 = y_b0 + np.log(D[:, :, :b0_end]) - a[:, None, :b0_end]
        W_all_b0 = obs_b0.astype(np.float64) * _huber_weights(t_b0 - lnT_b0, 0.20)
        rho, tau = _fit_rho_tau_vec(t_b0, width[:, :b0_end], W_all_b0, diameter, rho, tau, reg_tau=2.0)

    if variant == "block0_only":
        return mix, gain, rho, tau

    # Initialize a on all M sweeps using current (rho, tau, D)
    lnT_base = np.log(rho)[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :]) - np.log(D)
    for e in range(E):
        for j in range(M):
            m = obs_slot[e, :, j]
            if np.any(m):
                a[e, j] = float(np.median(log_meas[e, m, j] - lnT_base[e, m, j]))
        a[e] -= a[e].mean()

    n_outer = 18 if variant != "strong_2stage" else 8
    use_hz = variant != "no_hz"
    use_mon = variant != "no_monitor"
    robust_mode_final = "huber" if variant in ("huber_joint", "strong_2stage") else "tukey"

    Y_fib = np.zeros((E, F, M), dtype=np.float64)
    obs_fib = np.zeros((E, F, M), dtype=bool)
    W = np.zeros((E, F, M), dtype=np.float64)
    sigma_est = 0.05

    for it in range(n_outer):
        # Compute per-epoch residual scale so one fast epoch never triggers premature Tukey zeroing on another!
        D = pg.drives_ref(bank, offsets, mix, gain, pattern)
        lnT = np.log(rho)[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :]) - np.log(D)
        mode = "huber" if (it < 10 or sigma_est > 0.065 or robust_mode_final == "huber") else "tukey"

        # 1. Exact within-pool permutation assignment pi[e, b]
        delta_pi = 0.22 if it < 4 else (4.685 * max(sigma_est, 0.025) if mode == "tukey" else 1.345 * max(sigma_est, 0.025))
        for e in range(E):
            pred_e = lnT[e] + a[e, None, :] + (h[e, :, None] * z[e, None, :] if use_hz else 0.0)
            for b in range(1, n_blocks):
                sl = slice(24 * b, 24 * (b + 1))
                ys = log_meas[e, :, sl]
                os_b = obs_slot[e, :, sl]
                pb = pred_e[:, sl]
                for members in pool_members:
                    k = len(members)
                    if k <= 1:
                        continue
                    ym = ys[members]
                    om = os_b[members]
                    pm = pb[members]
                    diff = ym[:, None, :] - pm[None, :, :]
                    loss_m = _robust_loss_val(np.where(om[:, None, :], diff, 0.0), delta_pi, mode)
                    cost = np.where(om[:, None, :], loss_m, 0.0).sum(axis=2)
                    r_ind, c_ind = linear_sum_assignment(cost)
                    pi[e, b, members[r_ind]] = members[c_ind]

        for e in range(E):
            for b in range(n_blocks):
                sl = slice(24 * b, 24 * (b + 1))
                fibs = pi[e, b]
                Y_fib[e, fibs, sl] = log_meas[e, :, sl]
                obs_fib[e, fibs, sl] = obs_slot[e, :, sl]
        Y_fib_safe = np.where(obs_fib, Y_fib, 0.0)

        pred = lnT + a[:, None, :] + (h[:, :, None] * z[:, None, :] if use_hz else 0.0)
        res = np.where(obs_fib, Y_fib_safe - pred, 0.0)
        sig_e = np.array([
            max(float(1.4826 * np.median(np.abs(res[e][obs_fib[e]]))) if np.any(obs_fib[e]) else 0.03, 0.015)
            for e in range(E)
        ])
        sigma_est = float(np.max(sig_e))
        for e in range(E):
            if it < 3:
                W[e] = obs_fib[e].astype(np.float64) * _huber_weights(res[e], max(0.15, 1.5 * sig_e[e]))
            elif mode == "tukey":
                W[e] = obs_fib[e].astype(np.float64) * _tukey_weights(res[e], 4.685 * sig_e[e])
            else:
                W[e] = obs_fib[e].astype(np.float64) * _huber_weights(res[e], 1.345 * sig_e[e])

        # 2. Update a[e] with differential monitor
        for e in range(E):
            R_a = np.where(obs_fib[e], Y_fib_safe[e] - lnT[e] - (h[e, :, None] * z[e, None, :] if use_hz else 0.0), 0.0)
            a[e] = _update_a_with_monitor(
                R_a, W[e], monitor[e], a[e], sigma_est, mode,
                use_monitor=use_mon,
                robust_monitor=(variant != "strong_2stage"),
            )

        # 3. Update (mix[e], gain[e]) BEFORE h*z settles so h*z doesn't swallow field error!
        if variant != "strong_2stage":
            lnT_rt = np.log(rho)[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :])
            for e in range(E):
                tgt_lnD = lnT_rt[e] + a[e, None, :] + (h[e, :, None] * z[e, None, :] if use_hz else 0.0) - Y_fib_safe[e]
                mix[e], gain[e] = _optimize_epoch_field(
                    bank, offsets, pattern[e], tgt_lnD, W[e], mix[e], gain[e],
                    maxiter=(10 if it < 6 else 14), reg_gain=(1.0 if it < 2 else 0.0),
                )
            D = pg.drives_ref(bank, offsets, mix, gain, pattern)
            lnT = np.log(rho)[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :]) - np.log(D)

        # 4. Update rank-1 h[e], z[e] (start after it >= 4 so fields lock in before h*z activates!)
        if use_hz and it >= 4:
            for e in range(E):
                U_e = np.where(obs_fib[e], Y_fib_safe[e] - lnT[e] - a[e, None, :], 0.0)
                h[e], z[e] = _update_hz(U_e, W[e], h[e], z[e], n_inner=4)

        # 5. Update shared (rho, tau)
        tgt_rt = np.where(obs_fib, Y_fib_safe + np.log(D) - a[:, None, :] - (h[:, :, None] * z[:, None, :] if use_hz else 0.0), 0.0)
        rho, tau = _fit_rho_tau_vec(tgt_rt, width, W, diameter, rho, tau, reg_tau=1e-5)

        # 5b. Joint (tau, a) ridge step anchored by monitor!
        if use_mon and it >= 2:
            rho, tau, a = _joint_tau_a_ridge_step(
                Y_fib_safe, obs_fib, W, D, width, monitor,
                rho, tau, a, h, z, use_hz, sigma_est, mode,
                robust_monitor=(variant != "strong_2stage"),
            )

    return mix, gain, rho, tau


def run_eval(variant: str, n_per_regime: int = 16):
    t0 = time.perf_counter()
    reg_means = {}
    for r_idx, spec in enumerate(pg.REGIME_SPECS):
        ms = []
        for p_idx in range(n_per_regime):
            study, truth = pg.generate_study(spec, seed=spec["seed_base"] + p_idx)
            bank, offsets = pg.load_af_ref(study["xyz"], study["lengths"], study["ve"])
            mix, gain, rho, tau = solve_study(bank, offsets, study, variant=variant)
            pred = dict(mix=mix, gain=gain, rho=rho, tau=tau)
            ms.append(_score_preparation(study, truth, pred))
        rm = {k: float(np.mean([m[k] for m in ms])) for k in ("drive", "threshold", "miss", "false", "curve")}
        rm["miss_priority"] = (2.0 * rm["miss"] + rm["false"]) / 3.0
        rm["false_priority"] = (rm["miss"] + 2.0 * rm["false"]) / 3.0
        reg_means[r_idx] = rm
    dt = time.perf_counter() - t0
    pooled = {k: float(np.mean([reg_means[r][k] for r in range(6)])) for k in ("drive", "threshold", "miss", "false", "curve")}
    worst = {k: float(max(reg_means[r][k] for r in range(6))) for k in ("drive", "threshold", "miss_priority", "false_priority", "curve")}
    print(f"\n=== VARIANT: {variant} (n={n_per_regime}/regime, time={dt:.1f}s) ===")
    for k, lim in POOLED_LIMITS.items():
        v = pooled[k]
        hr = 100.0 * (lim - v) / lim
        print(f"  POOLED {k:10s}: {v:.6f} / {lim:.6f}  headroom={hr:+6.1f}%  {'PASS' if v <= lim else 'FAIL'}")
    for k, lim in WORST_LIMITS.items():
        v = worst[k]
        hr = 100.0 * (lim - v) / lim
        print(f"  WORST  {k:14s}: {v:.6f} / {lim:.6f}  headroom={hr:+6.1f}%  {'PASS' if v <= lim else 'FAIL'}")
    for r in range(6):
        rm = reg_means[r]
        print(f"    R{r} ({pg.REGIME_SPECS[r]['name'][:22]:22s}): D={rm['drive']:.5f} T={rm['threshold']:.5f} M={rm['miss']:.5f} F={rm['false']:.5f} MP={rm['miss_priority']:.5f} FP={rm['false_priority']:.5f} C={rm['curve']:.5f}")


if __name__ == "__main__":
    n_per = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    run_eval(sys.argv[1], n_per_regime=n_per)
