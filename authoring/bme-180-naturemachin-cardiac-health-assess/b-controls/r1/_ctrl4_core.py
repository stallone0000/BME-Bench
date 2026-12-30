"""Fast Numba-JIT core for Control 4 (strong competent L2 + EWMA classical baseline)."""

import numpy as np
from numba import njit


@njit
def _cr(row, v):
    t = min(199.0, max(0.0, v))
    i = min(198, int(t))
    f = t - i
    a = row[max(i - 1, 0)]
    b = row[i]
    c = row[i + 1]
    d = row[min(i + 2, 199)]
    p = 0.5 * (c - a)
    q = a - 2.5 * b + 2.0 * c - 0.5 * d
    r = 0.5 * (3.0 * (b - c) + d - a)
    return b + f * (p + f * (q + f * r)), p + f * (2.0 * q + 3.0 * f * r)


@njit
def _pt(bank, ch, t, e):
    z = min(8.0, max(0.0, 4.0 * (e + 1.0)))
    i = min(7, int(z))
    a, da = _cr(bank[i, ch], t)
    b, db = _cr(bank[i + 1, ch], t)
    w = z - i
    return a + w * (b - a), da + w * (db - da), 4.0 * (b - a)


@njit
def _warp(u, s, q):
    if u < 36.0:
        return u, -1.0, 0.0, 0.0
    if u < 50.0 - 20.0 * s:
        k = 14.0 / (14.0 - 20.0 * s)
        return 36.0 + k * (u - 36.0), -k, 20.0 * k * (u - 36.0) / (14.0 - 20.0 * s), 0.0
    if u < 90.0 + 20.0 * s:
        k = 1.0 / (1.0 + s)
        return 70.0 + (u - 70.0) * k, -k, -(u - 70.0) * k * k, 0.0
    if u < 126.0 + q:
        k = 36.0 / (36.0 + q - 20.0 * s)
        f = (u - 90.0 - 20.0 * s) * k / 36.0
        return 90.0 + 36.0 * f, -k, -20.0 * k * (1.0 - f), -k * f
    return u - q, -1.0, 0.0, -1.0


@njit
def _init_d_rot(bank, y, valid, ids, x):
    best = 1.0e30
    k = min(8, max(0, int(round(4.0 * (1.0 + x[1])))))
    best_d = 0.0
    best_th = 0.0
    best_g = 1.0
    for lag in range(-10, 11):
        aa = ab = bb = ay = by = 0.0
        for c in range(2):
            a0 = b0 = y0 = 0.0
            n = 0
            for j in range(44, 104, 2):
                if valid[c, j]:
                    jj = min(199, max(0, j - lag))
                    a = bank[k, ids[c], jj]
                    b = (2 * c - 1) * bank[k, ids[1 - c], jj]
                    val = y[c, j]
                    a0 += a
                    b0 += b
                    y0 += val
                    n += 1
                    aa += a * a
                    ab += a * b
                    bb += b * b
                    ay += a * val
                    by += b * val
            if n > 0:
                aa -= a0 * a0 / n
                ab -= a0 * b0 / n
                bb -= b0 * b0 / n
                ay -= a0 * y0 / n
                by -= b0 * y0 / n
        det = (aa + 0.15) * (bb + 0.15) - ab * ab
        re = ((ay + 0.12) * (bb + 0.15) - by * ab) / det
        im = (by * (aa + 0.15) - (ay + 0.12) * ab) / det
        re = max(0.35, min(1.30, re))
        im = max(-0.95, min(0.95, im))
        sc = re * (re * aa - 2.0 * ay) + im * (im * bb - 2.0 * by) + 2.0 * re * im * ab + 0.01 * (lag - x[0]) ** 2
        if sc < best:
            best = sc
            best_d = float(lag)
            best_th = np.arctan2(im, re)
            best_g = min(1.22, max(0.78, np.hypot(im, re)))
    x[0] = best_d
    x[4] = best_th
    x[5] = best_g


@njit
def _fit_ecg_l2(bank, y, valid, ids, prior, h, first, switched):
    # State: [D, e, S, Q, theta, G, b0_0, b0_1, b0_2, b1_0, b1_1, b1_2] (L2 Gauss-Newton, ECG-only)
    x = prior.copy()
    _init_d_rot(bank, y, valid, ids, x)
    center = prior.copy()
    sd = np.array([1.4, 0.38, 0.065, 2.5, 0.10, 0.08, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15])
    if first:
        sd[:6] = np.array([8.0, 0.85, 0.15, 6.0, 0.65, 0.18])
    elif abs(x[4] - prior[4]) > 0.22 or abs(x[5] - prior[5]) > 0.15:
        sd[4] = 0.65
        sd[5] = 0.20
        center[4] = 0.0
        center[5] = 1.0
    prec = (0.048 / sd) ** 2
    cap = np.array([2.5, 0.45, 0.10, 4.0, 0.35, 0.22])
    bnd = np.array([10.0, 1.0, 0.22, 11.0, 0.84, 0.22])

    J = np.zeros((12, 400))
    res = np.zeros(400)
    for _ in range(7):
        ct = np.cos(x[4])
        st = np.sin(x[4])
        loss = 0.0
        m = 0
        for j in range(200):
            u = j - x[0]
            v, vd, vs, vq = _warp(u, x[2], x[3])
            if first:
                loc, ed, ev = x[1], 1.0, 0.0
            else:
                kb = 0.8 * min(1.0, max(0.0, (v - 90.0) / 12.0))
                loc = x[1] + kb * (h - x[1])
                ed = 1.0 - kb
                ev = 0.8 * (h - x[1]) / 12.0 if (90.0 < v < 102.0) else 0.0
            a, at, ae = _pt(bank, ids[0], v, loc)
            b, bt, be = _pt(bank, ids[1], v, loc)
            at += ae * ev
            bt += be * ev
            t = (j - 99.5) * 0.01
            for c in range(2):
                if not valid[c, j]:
                    continue
                for kk in range(12):
                    J[kk, m] = 0.0
                ca = ct if c == 0 else st
                cb = -st if c == 0 else ct
                base = ca * a + cb * b
                g = x[5]
                pred = g * base
                sl = g * (ca * at + cb * bt)
                J[0, m] = sl * vd
                J[1, m] = g * (ca * ae + cb * be) * ed
                J[2, m] = sl * vs
                J[3, m] = sl * vq
                J[4, m] = g * (cb * a - ca * b)
                J[5, m] = base
                off = 6 + c * 3
                J[off, m] = 1.0
                J[off + 1, m] = t
                J[off + 2, m] = 1.5 * t * t - 0.5
                pred += x[off] + x[off + 1] * t + x[off + 2] * (1.5 * t * t - 0.5)
                err = y[c, j] - pred
                res[m] = err
                loss += err * err
                m += 1
        res[m:] = 0.0
        H = J @ J.T
        g_vec = J @ res
        for kk in range(12):
            H[kk, kk] += prec[kk]
            g_vec[kk] -= (x[kk] - center[kk]) * prec[kk]
            loss += (x[kk] - center[kk]) ** 2 * prec[kk]
        delta = np.linalg.solve(H, g_vec)
        for kk in range(6):
            b0 = 1.0 if kk == 5 else 0.0
            x[kk] = b0 + min(bnd[kk], max(-bnd[kk], x[kk] - b0 + max(-cap[kk], min(cap[kk], delta[kk]))))
        x[6:] += delta[6:]
    return loss + (0.04 if switched else 0.0), x


@njit
def _fit_ppg_outage(bank, y_ppg, valid_ppg, g_cur, d_pred, e_pred):
    best = 1.0e30
    best_e = e_pred
    for ei in range(21):
        e_try = -1.0 + 0.1 * ei
        s = 0.0
        mean_r = 0.0
        n = 0
        for j in range(75, 175):
            if valid_ppg[j]:
                p_val, _, _ = _pt(bank, 12, j - d_pred, e_try)
                r = y_ppg[j] - g_cur * p_val
                s += r * r
                mean_r += r
                n += 1
        if n > 0:
            cost = (s - mean_r * mean_r / n) / n + 0.015 * (e_try - e_pred) ** 2
            if cost < best:
                best = cost
                best_e = e_try
    return best_e


@njit
def _synth(bank, x, h, first):
    out = np.empty((1, 12, 200))
    for j in range(200):
        v = _warp(j - x[0], x[2], x[3])[0]
        if first:
            e = x[1]
        else:
            kb = 0.8 * min(1.0, max(0.0, (v - 90.0) / 12.0))
            e = x[1] + kb * (h - x[1])
        for k in range(12):
            out[0, k, j] = _pt(bank, k, v, e)[0]
    # Exact limb identities
    for j in range(200):
        out[0, 2, j] = out[0, 1, j] - out[0, 0, j]
        out[0, 3, j] = -0.5 * (out[0, 0, j] + out[0, 1, j])
        out[0, 4, j] = out[0, 0, j] - 0.5 * out[0, 1, j]
        out[0, 5, j] = out[0, 1, j] - 0.5 * out[0, 0, j]
    return np.clip(out, -4.0, 4.0)


def run_step(head, y, ids, lost, ref):
    if not ref.any():
        return np.zeros((1, 12, 200), dtype=np.float64)
    order = ids.argsort()
    ids_s = ids[order]
    valid = np.repeat(~lost[0, order], 25, axis=1)
    y_s = y[0, order].astype(np.float64)
    missing = not valid[:2].any()
    first = not hasattr(head, "_c4_state")
    prior = np.zeros(12, dtype=np.float64)
    prior[5] = 1.0
    mode, h = 0, 0.0
    if not first:
        mode, h, prev = head._c4_state
        prior[:6] = prev[:6]
        prior[0] *= 0.95
        prior[2] *= 0.95
        prior[3] *= 0.95

    if missing:
        x = prior.copy()
        x[1] = _fit_ppg_outage(ref[mode], y_s[2], valid[2], x[5], x[0], x[1])
        p = mode
    else:
        best_sc = 1.0e30
        p = 0
        x = prior.copy()
        for pat in (0, 1):
            sc, cand = _fit_ecg_l2(ref[pat], y_s[:2], valid[:2], ids_s[:2], prior, h, first, (not first) and (pat != mode))
            if sc < best_sc:
                best_sc = sc
                p = pat
                x = cand
        if not first and abs(x[4] - prior[4]) < 0.16 and abs(x[5] - prior[5]) < 0.10:
            x[4] = 0.7 * prior[4] + 0.3 * x[4]
            x[5] = 0.7 * prior[5] + 0.3 * x[5]

    h_next = x[1] if first else (0.8 * h + 0.2 * x[1])
    head._c4_state = (p, h_next, x)
    return _synth(ref[p], x, h, first)
