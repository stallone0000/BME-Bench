"""Control 5: Strong Convex TV+L1 Deconvolution Baseline (with near-exact registration).
Uses high-accuracy 6-block rigid registration (D ~ 0.01) + per-vessel asymmetric IRLS
baseline/drift + PSF-equalized mixing detection + FISTA/ISTA convex non-negative
deconvolution with Total Variation (TV) + L1 regularization and connected-component
cleanup. Represents a very strong convex-optimization classical solver without exact
piecewise-linear sparse-support modeling.
"""
import math
import numpy as np


def _blocks(parent, level):
    e = len(level)
    blk = np.full(e, -1, dtype=np.int64)
    blk[level <= 2] = 0
    lobars = np.flatnonzero(level == 3)
    m = {int(n): idx + 1 for idx, n in enumerate(lobars)}
    for i in range(e):
        if level[i] == 3:
            blk[i] = m[i]
        elif level[i] == 4:
            blk[i] = m[int(parent[i])]
    return blk


def _gauss_kernel(sigma: float) -> np.ndarray:
    rad = int(math.floor(4.0 * float(sigma) + 0.5))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


def _blur_1d_nearest(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-6:
        return arr.copy()
    k = _gauss_kernel(sigma)
    rad = len(k) // 2
    if rad == 0:
        return arr.copy()
    p = np.pad(arr, ((0, 0), (rad, rad)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, len(k), axis=1)
    return np.einsum("ewk,k->ew", win, k)


def _psf_matrix_32(sigma: float) -> np.ndarray:
    k = _gauss_kernel(sigma)
    rad = len(k) // 2
    A = np.zeros((32, 32), dtype=np.float64)
    for j in range(32):
        pos = 4 + j
        for off, w in zip(range(-rad, rad + 1), k):
            src = min(39, max(0, pos + off))
            if 4 <= src <= 35:
                A[j, src - 4] += w
    return A


def register(case):
    parent = case["parent"]
    level = case["level"]
    hu = case["hu"]
    radius = case["radius"]
    blood = case["blood"]
    psf = case["psf"]
    noise = case["noise"]
    blk = _blocks(parent, level)
    e = len(level)

    y = np.zeros((e, 2, 40), dtype=np.float64)
    valid_mask = np.isfinite(hu)
    for p in range(2):
        for i in range(e):
            v = hu[i, p] - 45.0
            fin = valid_mask[i, p]
            if fin.sum() >= 6:
                cap = blood[i, p] * 1.15 + 3.5 * noise[p]
                good = fin & (v <= cap)
                vals = v[good] if good.sum() >= 6 else v[fin]
                b_est = max(float(np.quantile(vals, 0.80)), 0.55 * float(blood[i, p]), 20.0)
            else:
                b_est = max(float(blood[i, p]), 20.0)
            yi = 1.0 - v / b_est
            s_p = float(noise[p]) / b_est
            yi = np.where(fin, np.clip(yi, -3.5 * s_p, 1.25 + 3.5 * s_p), np.nan)
            y[i, p] = yi

    y_eq = y.copy()
    for p in range(2):
        for i in range(e):
            fin = np.isfinite(y_eq[i, p])
            if 0 < fin.sum() < 40:
                xp = np.flatnonzero(fin)
                y_eq[i, p] = np.interp(np.arange(40), xp, y_eq[i, p, xp])
            elif fin.sum() == 0:
                y_eq[i, p] = 0.0
    s0, s1 = float(psf[0]), float(psf[1])
    if s1 > s0 + 0.08:
        y_eq[:, 0, :] = _blur_1d_nearest(y_eq[:, 0, :], math.sqrt(s1 * s1 - s0 * s0))
    elif s0 > s1 + 0.08:
        y_eq[:, 1, :] = _blur_1d_nearest(y_eq[:, 1, :], math.sqrt(s0 * s0 - s1 * s1))

    lr0 = np.log(np.maximum(radius[:, 0, :], 1e-3))
    lr1 = np.log(np.maximum(radius[:, 1, :], 1e-3))
    t40 = np.linspace(-1.0, 1.0, 40)

    def _detrend(arr):
        m = arr.mean(axis=1, keepdims=True)
        slope = ((arr - m) @ t40) / (t40 @ t40)
        return arr - m - slope[:, None] * t40[None, :]

    fr0 = _detrend(lr0)
    fr1 = _detrend(lr1)
    d1_r0 = np.diff(lr0, axis=1)
    d1_r1 = np.diff(lr1, axis=1)
    sig_r0 = np.std(fr0, axis=1) + 1e-4
    excess_r = max(0.0, float(np.median(np.std(d1_r1, axis=1))) / (float(np.median(np.std(d1_r0, axis=1))) + 1e-6) - 1.0)
    w_rad = 2.6 / (1.0 + 0.6 * excess_r * excess_r)
    s_hu_edge = np.hypot(noise[0] / np.maximum(blood[:, 0], 20.0),
                         noise[1] / np.maximum(blood[:, 1], 20.0))

    out = np.zeros(e, dtype=np.int64)
    for b in range(6):
        rows = np.flatnonzero(blk == b)
        best_d, best_score = 0, np.inf
        for d in range(-3, 4):
            total_cost = 0.0
            for i in rows:
                a = y_eq[i, 0, 4:36]
                c = y_eq[i, 1, 4 + d:36 + d]
                m = valid_mask[i, 0, 4:36] & valid_mask[i, 1, 4 + d:36 + d]
                if m.sum() >= 6:
                    diff_raw = a[m] - c[m]
                    med_off = float(np.median(diff_raw))
                    diff = (diff_raw - med_off) / max(float(s_hu_edge[i]), 0.025)
                    total_cost += 3.0 * float(np.mean(np.log1p(0.5 * diff * diff)))
                r0_w = fr0[i, 4:36]
                r1_w = fr1[i, 4 + d:36 + d]
                r0_c = r0_w - r0_w.mean()
                r1_c = r1_w - r1_w.mean()
                rdiff = (r0_c - r1_c) / float(sig_r0[i])
                rad_c = float(np.mean(np.log1p(0.8 * rdiff * rdiff)))
                dr0_w = d1_r0[i, 4:35]
                dr1_w = d1_r1[i, 4 + d:35 + d]
                dr_scale = max(float(np.std(dr0_w)), 0.008)
                drdiff = (dr0_w - dr1_w) / dr_scale
                drad_c = float(np.mean(np.log1p(0.5 * drdiff * drdiff)))
                total_cost += w_rad * (0.7 * rad_c + 0.5 * drad_c)
            if total_cost < best_score:
                best_score = total_cost
                best_d = d
        out[rows] = best_d
    return out


def _estimate_baseline(raw_enh, b_prior, noise_std):
    t = np.linspace(-1.0, 1.0, 32)
    A = np.column_stack([np.ones(32), t])
    fin = np.isfinite(raw_enh)
    if fin.sum() < 6:
        return np.full(32, max(b_prior, 20.0), dtype=np.float64), fin
    s = max(noise_std, 4.0)
    good = fin & (raw_enh <= b_prior * 1.15 + 3.5 * s)
    if good.sum() < 6:
        good = fin
    idx = np.flatnonzero(good)
    y = raw_enh[idx]
    coef = np.array([float(np.clip(np.quantile(y, 0.72), 0.75 * b_prior, 1.20 * b_prior)), 0.0])
    for _ in range(5):
        res = y - A[idx] @ coef
        w = np.ones_like(res)
        neg = res < -1.8 * s
        w[neg] = np.exp(-0.5 * ((res[neg] + 1.8 * s) / (0.9 * s)) ** 2) * 0.15
        pos = res > 2.8 * s
        w[pos] = 0.05 / (1.0 + ((res[pos] - 2.8 * s) / s) ** 2)
        Aw = A[idx] * w[:, None]
        coef = np.linalg.solve(Aw.T @ A[idx] + np.diag([0.08, 0.8]), Aw.T @ y + np.array([0.08 * b_prior, 0.0]))
    base = np.clip(A @ coef, 0.60 * b_prior, 1.35 * b_prior)
    res_all = raw_enh - base
    is_streak = np.zeros(32, dtype=bool)
    is_streak[fin] = res_all[fin] > 3.6 * s
    for j in range(32):
        if not fin[j]:
            continue
        nbrs = [raw_enh[k] for k in (j - 1, j + 1) if 0 <= k < 32 and fin[k]]
        if nbrs and (min(nbrs) - raw_enh[j]) > 4.2 * s:
            is_streak[j] = True
    return base, fin & (~is_streak)


def _prox_tv_1d(v: np.ndarray, lam: float) -> np.ndarray:
    """Fast 1D proximal TV (Condat/projected dual gradient, 15 iters on 32 pts)."""
    if lam <= 0.0:
        return v.copy()
    u = np.zeros(len(v) - 1, dtype=np.float64)
    for _ in range(18):
        # div u
        x = v.copy()
        x[:-1] += u
        x[1:] -= u
        grad = np.diff(x)
        u = np.clip(u - 0.24 * grad, -lam, lam)
    x = v.copy()
    x[:-1] += u
    x[1:] -= u
    return x


def recover(case, shifts):
    hu = case["hu"]
    blood = case["blood"]
    psf = case["psf"]
    noise = case["noise"]
    e = hu.shape[0]
    G0 = _psf_matrix_32(float(psf[0]))
    G1 = _psf_matrix_32(float(psf[1]))
    s0_p, s1_p = float(psf[0]), float(psf[1])
    out = np.zeros((e, 32), dtype=np.float64)

    for i in range(e):
        raw0 = hu[i, 0] - 45.0
        raw1 = hu[i, 1] - 45.0
        base0, clean0 = _estimate_baseline(raw0, float(blood[i, 0]), float(noise[0]))
        base1, clean1 = _estimate_baseline(raw1, float(blood[i, 1]), float(noise[1]))
        obs0 = np.where(clean0, 1.0 - raw0 / base0, 0.0)
        obs1 = np.where(clean1, 1.0 - raw1 / base1, 0.0)
        sig0 = max(float(noise[0]) / max(float(np.mean(base0)), 20.0), 0.012)
        sig1 = max(float(noise[1]) / max(float(np.mean(base1)), 20.0), 0.012)

        both = clean0 & clean1
        obs0_cmp = obs0.copy()
        obs1_cmp = obs1.copy()
        if s1_p > s0_p + 0.08:
            obs0_cmp = _blur_1d_nearest(obs0_cmp[None, :], math.sqrt(s1_p * s1_p - s0_p * s0_p))[0]
        elif s0_p > s1_p + 0.08:
            obs1_cmp = _blur_1d_nearest(obs1_cmp[None, :], math.sqrt(s0_p * s0_p - s1_p * s1_p))[0]
        s_diff = math.hypot(sig0, sig1)
        mix0 = both & ((obs0_cmp - obs1_cmp) > 2.6 * s_diff) & (obs0_cmp > 0.12)
        mix1 = both & ((obs1_cmp - obs0_cmp) > 2.6 * s_diff) & (obs1_cmp > 0.12)
        m0 = clean0 & (~mix0)
        m1 = clean1 & (~mix1)

        iv0 = np.where(m0, 1.0 / (sig0 * sig0), 0.0)
        iv1 = np.where(m1, 1.0 / (sig1 * sig1), 0.0)
        # Screen null vessels
        d_min = np.where(both, np.minimum(obs0, obs1), np.where(m0, obs0, np.where(m1, obs1, 0.0)))
        if float(np.max(d_min)) < 0.08:
            continue

        # Build normal matrix H = G0^T W0 G0 + G1^T W1 G1 and rhs
        H = (G0.T * iv0[None, :]) @ G0 + (G1.T * iv1[None, :]) @ G1
        g_rhs = G0.T @ (iv0 * obs0) + G1.T @ (iv1 * obs1)
        L = float(np.linalg.norm(H, 2)) + 1e-6
        step = 1.0 / L
        # FISTA with TV + L1 regularization
        lam_l1 = 5.5
        lam_tv = 4.5
        x = np.zeros(32, dtype=np.float64)
        y = x.copy()
        t_f = 1.0
        for _ in range(45):
            grad = H @ y - g_rhs
            z = y - step * grad
            z = _prox_tv_1d(z, step * lam_tv)
            z = np.clip(z - step * lam_l1, 0.0, 1.0)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
            y = z + ((t_f - 1.0) / t_next) * (z - x)
            x = z
            t_f = t_next

        # Connected-component cleanup
        x[x < 0.05] = 0.0
        if x.max() < 0.11:
            continue
        nz = x > 0
        best_seg, best_en = None, 0.0
        j = 0
        while j < 32:
            if nz[j]:
                k = j
                while k < 32 and nz[k]:
                    k += 1
                en = float(np.sum(x[j:k] ** 2))
                if en > best_en:
                    best_en = en
                    best_seg = (j, k)
                j = k
            else:
                j += 1
        if best_seg is not None and (best_seg[1] - best_seg[0]) >= 2:
            out[i, best_seg[0]:best_seg[1]] = x[best_seg[0]:best_seg[1]]

    return np.clip(out, 0.0, 1.0)
