"""Control 4: Strong, competent classical baseline (Huber-IRLS + permutation + bias + p search + diagonal prior).

This represents a genuinely strong, bug-free classical solution:
- Corrects all 6 limb terminal permutations via joint frontal score
- Corrects Wilson Central Terminal chest reference bias
- Searches low-pass pole p in [dial-0.115, dial+0.115] clamped to [0.22, 0.72]
- Projects out per-trace offset and linear drift
- Uses Huber IRLS to resist motion steps and burst artifacts
- Jointly optimizes timing (c, d, w) and amplitudes (A, B) with Gauss-Newton
- Uses diagonal prior shrinkage from previous visit (ignores full AR(1) whitening,
  exact step-changepoint marginalization, per-beat jitter estimation, and full
  95x95 correlated Kalman covariance propagation through `load`).
"""
from itertools import permutations
import numpy as np
from scipy.signal import lfilter
from utils.plant import FS, LEADS, M, render

_E = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
PERM_MATS = [np.vstack([_E[p1] - _E[p0], _E[p2] - _E[p0]]) for (p0, p1, p2) in permutations([0, 1, 2])]

_T_GRID = np.linspace(-1.0, 1.0, 300, dtype=np.float64)
_Q_BASE, _ = np.linalg.qr(np.column_stack([np.ones(300, dtype=np.float64), _T_GRID]))


def _detrend(arr):
    return arr - (arr @ _Q_BASE) @ _Q_BASE.T


def _filt_basis(c, d, w, u, phase, p, hp):
    offset = phase[:, :-1, None] - c - u[:, None, None] * d
    delta = (offset + np.pi) % (2.0 * np.pi) - np.pi
    force = -delta * np.exp(-0.5 * (delta / w) ** 2)  # (10, 299, 5)
    pad = np.pad(force.transpose(0, 2, 1), ((0, 0), (0, 0), (1, 0)))  # (10, 5, 300)
    V = lfilter([1.0 / FS], [1.0, -(1.0 - 1.0 / FS)], pad, axis=-1)
    L = lfilter([1.0 - p], [1.0, -p], V, axis=-1)
    H = lfilter([1.0, -1.0], [1.0, -hp], L, axis=-1)
    return _detrend(H)  # (10, 5, 300)


def _solve_frontal_ab(y_det, valid, H, u, sigma, P2, weights=None, prior_ab=None, prior_prec=None):
    """Solve 20 frontal amplitude params [A_I, A_II, B_I, B_II] under permutation P2."""
    # Observed frontal lead l = (LEADS @ P2)[l, 0]*I + (LEADS @ P2)[l, 1]*II
    C = LEADS @ P2  # (6, 2)
    XtX = np.zeros((20, 20), dtype=np.float64)
    Xty = np.zeros(20, dtype=np.float64)
    for b in range(10):
        Hb = H[b]  # (5, 300)
        ub = u[b]
        for l in range(6):
            if not valid[b, l]:
                continue
            inv_var = 1.0 / (sigma[b, l] ** 2)
            w_t = inv_var if weights is None else inv_var * weights[b, l]  # scalar or (300,)
            # Build 20 x 300 design for this trace: [c0*Hb, c1*Hb, c0*u*Hb, c1*u*Hb]
            c0, c1 = C[l, 0], C[l, 1]
            # Weighted inner products of Hb (5, 300)
            if np.ndim(w_t) == 0:
                G = w_t * (Hb @ Hb.T)  # (5, 5)
                hy = w_t * (Hb @ y_det[b, l])  # (5,)
            else:
                Hw = Hb * w_t[None, :]
                G = Hw @ Hb.T
                hy = Hw @ y_det[b, l]
            coeffs = np.array([c0, c1, c0 * ub, c1 * ub], dtype=np.float64)
            # Outer product of 4-vec with 5x5 block
            XtX += np.kron(np.outer(coeffs, coeffs), G)
            Xty += np.kron(coeffs, hy)
    if prior_ab is not None and prior_prec is not None:
        XtX += np.diag(prior_prec)
        Xty += prior_prec * prior_ab
    else:
        XtX += 1e-6 * np.eye(20)
    theta = np.linalg.solve(XtX, Xty)
    A_limb = theta[:10].reshape(2, 5)
    B_limb = theta[10:].reshape(2, 5)
    return A_limb, B_limb


def _predict_frontal(H, u, P2, A_limb, B_limb):
    C = LEADS @ P2  # (6, 2)
    # gains: (10, 6, 5)
    ab = A_limb[None, :, :] + u[:, None, None] * B_limb[None, :, :]  # (10, 2, 5)
    gains = np.einsum("li,bik->blk", C, ab)
    return np.einsum("blk,bkt->blt", gains, H)


def _solve_chest_ab(y_det, valid, H, u, sigma, P2, bias, A_limb, B_limb, weights=None, prior_ab=None, prior_prec=None):
    """Solve each chest lead V1..V6 after removing recorded WCT reference bias."""
    ab_limb = A_limb[None, :, :] + u[:, None, None] * B_limb[None, :, :]  # (10, 2, 5)
    # Recorded [I', II'] = P2 @ [I, II]
    ab_rec = np.einsum("ij,bjk->bik", P2, ab_limb)  # (10, 2, 5)
    # bias term for chest c: bias[c,0]*I' + bias[c,1]*II'
    bias_gains = np.einsum("ci,bik->bck", bias, ab_rec)  # (10, 6, 5)
    bias_sig = np.einsum("bck,bkt->bct", bias_gains, H)  # (10, 6, 300)

    A_ch = np.zeros((6, 5), dtype=np.float64)
    B_ch = np.zeros((6, 5), dtype=np.float64)
    for c_idx in range(6):
        ch = 6 + c_idx
        XtX = np.zeros((10, 10), dtype=np.float64)
        Xty = np.zeros(10, dtype=np.float64)
        for b in range(10):
            if not valid[b, ch]:
                continue
            y_corr = y_det[b, ch] + bias_sig[b, c_idx]
            inv_var = 1.0 / (sigma[b, ch] ** 2)
            w_t = inv_var if weights is None else inv_var * weights[b, ch]
            Hb = H[b]
            ub = u[b]
            if np.ndim(w_t) == 0:
                G = w_t * (Hb @ Hb.T)
                hy = w_t * (Hb @ y_corr)
            else:
                Hw = Hb * w_t[None, :]
                G = Hw @ Hb.T
                hy = Hw @ y_corr
            coeffs = np.array([1.0, ub], dtype=np.float64)
            XtX += np.kron(np.outer(coeffs, coeffs), G)
            Xty += np.kron(coeffs, hy)
        if prior_ab is not None and prior_prec is not None:
            p_vec = prior_ab[c_idx]
            pr_vec = prior_prec[c_idx]
            XtX += np.diag(pr_vec)
            Xty += pr_vec * p_vec
        else:
            XtX += 1e-6 * np.eye(10)
        theta = np.linalg.solve(XtX, Xty)
        A_ch[c_idx] = theta[:5]
        B_ch[c_idx] = theta[5:]
    return A_ch, B_ch


def _huber_weights(resid, sigma, delta=2.2):
    # Per-sample Huber weight on normalized residuals
    z = np.abs(resid) / (sigma[:, :, None] + 1e-9)
    w = np.where(z <= delta, 1.0, delta / np.maximum(z, 1e-12))
    return w


def _clip_eta(c, d, w, A, B):
    w = np.clip(w, 0.036, 0.499)
    # Enforce |c| + |d| <= 2.94
    s = np.abs(c) + np.abs(d)
    over = s > 2.94
    if np.any(over):
        sc = 2.94 / s[over]
        c[over] *= sc
        d[over] *= sc
    # Enforce adjacent center gap >= 0.042 for u in {-1, +1}
    for _ in range(5):
        for k in range(4):
            for uv in (-1.0, 1.0):
                gap = (c[k + 1] + uv * d[k + 1]) - (c[k] + uv * d[k])
                if gap < 0.042:
                    mid = 0.5 * (c[k] + c[k + 1])
                    c[k] = mid - 0.025
                    c[k + 1] = mid + 0.025
                    d[k] *= 0.5
                    d[k + 1] *= 0.5
    tot = np.abs(A) + np.abs(B)
    over_ab = tot > 5950.0
    if np.any(over_ab):
        sc = 5950.0 / tot[over_ab]
        A[over_ab] *= sc
        B[over_ab] *= sc
    return c, d, w, A, B


def fit(data):
    epoch = int(data["epoch"])
    y = data["y"]
    phase = data["phase"]
    u = data["u"]
    center = data["center"]
    width = data["width"]
    load = data["load"]
    sd = data["sd"]
    bias = data["bias"]
    hp = float(data["hp"])
    dial = float(data["dial"])
    sigma = data["sigma"]
    prev = data["previous"]

    valid = np.all(np.isfinite(y), axis=-1)  # (10, 12)
    y_det = np.zeros_like(y)
    y_det[valid] = _detrend(y[valid])

    # Diagonal process variance in x-space (ignores off-diagonal correlated Kalman updates)
    proc_var_x = np.sum(load * load, axis=1) + sd * sd

    if prev is None:
        c = center.copy()
        d = np.zeros(5, dtype=np.float64)
        w = np.clip(width.copy(), 0.036, 0.499)
        A_prev = np.zeros((8, 5), dtype=np.float64)
        B_prev = np.zeros((8, 5), dtype=np.float64)
    else:
        c, d, w, A_prev, B_prev = [arr.copy() for arr in prev]

    # Build diagonal prior precisions in (A, B) space for follow-up
    if prev is not None:
        scale_w = (w * w) / 7.5  # xA = A * scale_w => var(A) = var(xA) / scale_w^2
        var_A = proc_var_x[:40].reshape(8, 5) / np.maximum(scale_w[None, :] ** 2, 1e-12)
        var_B = proc_var_x[40:80].reshape(8, 5) / np.maximum(scale_w[None, :] ** 2, 1e-12)
        # Scale up slightly because diagonal prior ignores cross-visit posterior cov
        prec_A = 0.65 / np.maximum(var_A, 1e-12)
        prec_B = 0.65 / np.maximum(var_B, 1e-12)
        fr_prior_ab = np.concatenate([A_prev[:2].ravel(), B_prev[:2].ravel()])
        fr_prior_pr = np.concatenate([prec_A[:2].ravel(), prec_B[:2].ravel()])
        ch_prior_ab = np.hstack([A_prev[2:], B_prev[2:]])  # (6, 10)
        ch_prior_pr = np.hstack([prec_A[2:], prec_B[2:]])  # (6, 10)
    else:
        fr_prior_ab = fr_prior_pr = ch_prior_ab = ch_prior_pr = None

    # Step 1: Identify limb permutation (at epoch 0 fixed to identity 0) + initial p search
    p_lo = max(0.22, dial - 0.115)
    p_hi = min(0.72, dial + 0.115)
    p_grid = np.linspace(p_lo, p_hi, 7)

    best_perm = 0
    best_p = float(np.clip(dial, p_lo, p_hi))
    cand_perms = [0] if epoch == 0 else list(range(6))

    H_init = _filt_basis(c, d, w, u, phase, best_p, hp)
    best_score = float("inf")
    for pidx in cand_perms:
        P2 = PERM_MATS[pidx]
        Al, Bl = _solve_frontal_ab(y_det, valid, H_init, u, sigma, P2,
                                   prior_ab=fr_prior_ab, prior_prec=fr_prior_pr)
        pred = _predict_frontal(H_init, u, P2, Al, Bl)
        res = (y_det[:, :6, :] - pred) / (sigma[:, :6, None] + 1e-9)
        # Huber loss for permutation scoring (robust to motion steps)
        mask = valid[:, :6]
        r_abs = np.abs(res[mask])
        loss = float(np.mean(np.where(r_abs <= 2.5, 0.5 * r_abs * r_abs, 2.5 * (r_abs - 1.25))))
        if prev is not None:
            # Add mild prior penalty so sign/permutation aligns with subject's previous ECG
            dA = (Al - A_prev[:2]) * (w[None, :] ** 2 / 7.5)
            loss += 1.5 * float(np.mean(dA * dA))
        if loss < best_score:
            best_score = loss
            best_perm = pidx

    P2 = PERM_MATS[best_perm]

    # Step 2: Refine p on 7-point grid using all valid leads with Huber scoring
    best_p_loss = float("inf")
    for p_cand in p_grid:
        Hc = _filt_basis(c, d, w, u, phase, float(p_cand), hp)
        Al, Bl = _solve_frontal_ab(y_det, valid, Hc, u, sigma, P2,
                                   prior_ab=fr_prior_ab, prior_prec=fr_prior_pr)
        pred = _predict_frontal(Hc, u, P2, Al, Bl)
        res = (y_det[:, :6, :] - pred)[valid[:, :6]] / (sigma[:, :6, None][valid[:, :6]] + 1e-9)
        r_abs = np.abs(res)
        loss = float(np.mean(np.where(r_abs <= 2.5, 0.5 * r_abs * r_abs, 2.5 * (r_abs - 1.25))))
        if loss < best_p_loss:
            best_p_loss = loss
            best_p = float(p_cand)

    # Step 3: Alternating Huber-IRLS + Gauss-Newton on timing (c, d, w) and p (4 outer rounds)
    weights = np.ones((10, 12, 300), dtype=np.float64)
    p_curr = best_p

    for _outer in range(4):
        H = _filt_basis(c, d, w, u, phase, p_curr, hp)
        Al, Bl = _solve_frontal_ab(y_det, valid, H, u, sigma, P2, weights=weights,
                                   prior_ab=fr_prior_ab, prior_prec=fr_prior_pr)
        Ac, Bc = _solve_chest_ab(y_det, valid, H, u, sigma, P2, bias, Al, Bl, weights=weights,
                                 prior_ab=ch_prior_ab, prior_prec=ch_prior_pr)
        A = np.vstack([Al, Ac])
        B = np.vstack([Bl, Bc])

        # Compute full 12-lead predicted detrended filtered signal
        C_fr = LEADS @ P2
        ab_l = Al[None, :, :] + u[:, None, None] * Bl[None, :, :]
        ab_rec = np.einsum("ij,bjk->bik", P2, ab_l)
        ab_ch = Ac[None, :, :] + u[:, None, None] * Bc[None, :, :] - np.einsum("ci,bik->bck", bias, ab_rec)
        gains = np.concatenate([np.einsum("li,bik->blk", C_fr, ab_l), ab_ch], axis=1)  # (10, 12, 5)
        pred = np.einsum("blk,bkt->blt", gains, H)
        resid = y_det - pred
        weights = _huber_weights(resid, sigma, delta=2.2)

        # Gauss-Newton update on 16 nonlinear parameters: [c(5), d(5), w(5), p(1)]
        theta_nl = np.concatenate([c, d, w, [p_curr]])
        eps_fd = 1e-4
        # Weighted residual vector on valid traces
        sw = np.sqrt(weights[valid]) / (sigma[valid][:, None] + 1e-9)
        r0 = (resid[valid] * sw).ravel()
        J = np.empty((r0.size, 16), dtype=np.float64)
        for j in range(16):
            tp = theta_nl.copy()
            tp[j] += eps_fd
            if j == 15:
                tp[j] = min(p_hi, tp[j])
                step_j = tp[j] - theta_nl[j]
                if step_j < 1e-6:
                    tp[j] = theta_nl[j] - eps_fd
                    step_j = -eps_fd
            else:
                step_j = eps_fd
            Hp = _filt_basis(tp[:5], tp[5:10], np.clip(tp[10:15], 0.036, 0.499), u, phase, float(tp[15]), hp)
            pred_p = np.einsum("blk,bkt->blt", gains, Hp)
            J[:, j] = (((pred_p[valid] - pred[valid]) / step_j) * sw).ravel()

        # Prior regularization on (c, d, w)
        JtJ = J.T @ J + 1e-2 * np.eye(16)
        Jtr = J.T @ r0
        if prev is not None:
            t_prior = np.concatenate([prev[0], prev[1], prev[2]])
            t_var = proc_var_x[80:95] * (np.concatenate([width, width, width]) ** 2)
            t_pr = 0.65 / np.maximum(t_var, 1e-10)
            JtJ[:15, :15] += np.diag(t_pr)
            Jtr[:15] -= t_pr * (theta_nl[:15] - t_prior)

        try:
            delta_nl = np.linalg.solve(JtJ, Jtr)
        except np.linalg.LinAlgError:
            break
        # Damped step
        step_scale = 0.7
        c = c + step_scale * np.clip(delta_nl[:5], -0.08, 0.08)
        d = d + step_scale * np.clip(delta_nl[5:10], -0.08, 0.08)
        w = np.clip(w + step_scale * np.clip(delta_nl[10:15], -0.04, 0.04), 0.036, 0.499)
        p_curr = float(np.clip(p_curr + step_scale * np.clip(delta_nl[15], -0.05, 0.05), p_lo, p_hi))

    # Final amplitude refit with converged timing and Huber weights
    H = _filt_basis(c, d, w, u, phase, p_curr, hp)
    Al, Bl = _solve_frontal_ab(y_det, valid, H, u, sigma, P2, weights=weights,
                               prior_ab=fr_prior_ab, prior_prec=fr_prior_pr)
    Ac, Bc = _solve_chest_ab(y_det, valid, H, u, sigma, P2, bias, Al, Bl, weights=weights,
                             prior_ab=ch_prior_ab, prior_prec=ch_prior_pr)
    A = np.vstack([Al, Ac])
    B = np.vstack([Bl, Bc])

    c, d, w, A, B = _clip_eta(c, d, w, A, B)
    return (c.astype(np.float64), d.astype(np.float64), w.astype(np.float64),
            A.astype(np.float64), B.astype(np.float64))
