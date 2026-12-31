#!/usr/bin/env bash
# Control 6: Stronger Nonlinear Registration Baseline (robust IRLS+DCT conditioning + coarse global search + L-BFGS smooth spatial timing/amplitude registration + spatial-Laplacian residual, WITHOUT derivative-coupled conduction objective / spectral reweighting / within-beat warp)
set -euo pipefail

python3 - <<'PYEOF'
from pathlib import Path

mu = Path('/workspace/model_utils.py').read_text()
pref_mu = mu.split('# Extension boundary')[0] + '# Extension boundary\n'
Path('/workspace/model_utils.py').write_text(pref_mu + '''
_SVD_CACHE = {}

def _get_svd(A):
    key = A.tobytes()[:64]
    if key not in _SVD_CACHE:
        _SVD_CACHE[key] = np.linalg.svd(A, full_matrices=False)
    return _SVD_CACHE[key]

def condition(A, y, reference, points):
    M, T = y.shape
    t_lin = np.linspace(0.0, 1.0, T)[None, :]
    left_m = np.median(y[:, :6], axis=1, keepdims=True)
    right_m = np.median(y[:, -6:], axis=1, keepdims=True)
    y0 = y - ((1.0 - t_lin) * left_m + t_lin * right_m)
    y0 = y0 - np.median(y0, axis=0, keepdims=True)
    left_m = np.median(y0[:, :6], axis=1, keepdims=True)
    right_m = np.median(y0[:, -6:], axis=1, keepdims=True)
    y0 = y0 - ((1.0 - t_lin) * left_m + t_lin * right_m)

    U, s, _ = _get_svd(A)
    k = int(np.sum(s >= 1e-3 * s[0]))
    Uk = U[:, :k]
    Uc = np.hstack([Uk, np.full((M, 1), 1.0 / np.sqrt(M))])
    Ta = T - 12

    hp = np.diff(y0[:, 6:T - 6], n=2, axis=1)
    hp_mad = np.median(np.abs(hp), axis=1)
    med_hp = np.median(hp_mad) + 1e-12
    clip_lim = 8.0 * np.median(np.abs(y0[:, 6:T - 6])) + 1e-6
    W = np.where(np.abs(y0) <= clip_lim, 1.0, clip_lim / (np.abs(y0) + 1e-12))
    W[hp_mad > 4.0 * med_hp, :] *= 0.05

    C = np.zeros((k, Ta))
    for _ in range(6):
        y_fit = np.zeros((M, Ta))
        for j in range(Ta):
            ti = j + 6
            w = W[:, ti]
            Uw = Uc * w[:, None]
            coef = np.linalg.solve(Uc.T @ Uw + 1e-7 * np.eye(k + 1), Uw.T @ y0[:, ti])
            C[:, j] = coef[:k]
            y_fit[:, j] = Uc @ coef
        r = y0[:, 6:T - 6] - y_fit
        scale = 1.4826 * np.median(np.abs(r)) + 1e-12
        delta = 1.8 * scale
        W_act = np.where(np.abs(r) <= delta, 1.0, delta / (np.abs(r) + 1e-12))
        W_act = np.where(np.abs(r) > 5.0 * scale, 1e-4, W_act)
        lead_mad = np.median(np.abs(r), axis=1)
        med_lm = np.median(lead_mad) + 1e-12
        lead_w = np.where(lead_mad <= 3.0 * med_lm, 1.0, (2.5 * med_lm / (lead_mad + 1e-12)) ** 3)
        W[:, 6:T - 6] = W_act * lead_w[:, None]

    D2 = np.zeros((Ta - 2, Ta))
    for i in range(Ta - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    D2tD2 = D2.T @ D2
    for m_idx in range(k):
        lam_t = 0.02 if m_idx < 8 else (0.15 if m_idx < 18 else 1.2)
        C[m_idx] = np.linalg.solve(np.eye(Ta) + lam_t * D2tD2, C[m_idx])

    y_hat = np.zeros((M, T), dtype=np.float64)
    y_hat[:, 6:T - 6] = Uk @ C
    y_hat -= y_hat.mean(0, keepdims=True)
    return y_hat
''')

mo = Path('/workspace/models.py').read_text()
pref_mo = mo.split('# Extension boundary')[0] + '# Extension boundary\n'
Path('/workspace/models.py').write_text(pref_mo + '''    def restore(self, u, span, low, A, reference, points):
        from scipy.interpolate import CubicSpline
        from scipy.ndimage import gaussian_filter1d
        from scipy.optimize import minimize
        from scipy.spatial.distance import cdist
        if span == 0.0:
            return np.zeros_like(u)
        if not hasattr(Denoiser, '_cache'):
            Denoiser._cache = {}
        key_a = ('A', A.tobytes()[:64])
        if key_a not in Denoiser._cache:
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            keep = s >= 1e-3 * s[0]
            Denoiser._cache[key_a] = (U[:, keep], s[keep], Vt[keep])
        U, s, Vt = Denoiser._cache[key_a]
        key_p = ('P', points.tobytes()[:64])
        if key_p not in Denoiser._cache:
            D = cdist(points, points)
            K = np.exp(-0.5 * (D / 25.0) ** 2)
            K -= K.mean(0)
            K -= K.mean(1, keepdims=True)
            eig, vec = np.linalg.eigh(K)
            basis = np.column_stack([np.ones(len(points)), vec[:, -16:] * np.sqrt(np.clip(eig[-16:], 0, None))])
            W = np.exp(-0.5 * (D / 8.0) ** 2)
            np.fill_diagonal(W, 0.0)
            L = np.diag(W.sum(1)) - W
            Denoiser._cache[key_p] = (basis, L.T @ L)
        basis, LtL = Denoiser._cache[key_p]

        h = u * span + low
        N, T = h.shape
        lam = 2e-6
        f = (s / (s ** 2 + lam)) * (1.0 + lam / (s ** 2 + lam))
        target = (Vt @ h) / f[:, None]
        B = s[:, None] * Vt

        t = np.arange(T, dtype=np.float64)
        mid = 0.5 * (T - 1)
        time = t - mid
        cs_br = CubicSpline(time, B @ reference, axis=1)
        best = (np.inf, 1.0, 0.0, 1.0)
        for rate in np.linspace(0.84, 1.18, 7):
            for offset in range(-12, 13, 3):
                loc = np.clip(time * rate + offset, time[0], time[-1])
                x = cs_br(loc)
                gain = float(np.clip(np.sum(target * x) / (np.sum(x * x) + 1e-16), 0.5, 1.6))
                loss = float(np.sum((target - gain * x) ** 2))
                if loss < best[0]:
                    best = (loss, rate, offset, gain)
        _, rate, offset, gain = best

        k = basis.shape[1]
        z = np.zeros(2 * k + 1)
        z[0] = offset
        z[k] = (gain - 1.0) / 0.05
        z[2 * k] = 30.0 * (rate - 1.0)
        rows = np.arange(N, dtype=np.int32)[:, None] * T
        table = gaussian_filter1d(reference, 1.0, axis=1).ravel()
        tgt = gaussian_filter1d(target, 1.0, axis=1)[:, 6:T - 6]
        frames = slice(6, T - 6)
        scale = float(np.sum(target ** 2)) / 32.0
        reg = np.ones_like(z) * (0.005 * scale)
        reg[[0, k, 2 * k]] = 0.0001 * scale

        def obj(zv):
            delay = basis @ zv[:k]
            amp = 1.0 + 0.05 * (basis @ zv[k:2 * k])
            loc = np.clip(delay[:, None] + (mid + time[frames] * (1.0 + zv[2 * k] / 30.0))[None, :], 0.0, T - 1.000001)
            idx_i = loc.astype(np.int32)
            idx = idx_i + rows
            fv = table[idx]
            df = table[idx + 1] - fv
            fv = fv + (loc - idx_i) * df
            e = B @ (amp[:, None] * fv) - tgt
            cost = 0.5 * (float(np.sum(e * e)) + float(zv @ (reg * zv)))
            back = B.T @ e
            g_amp = np.einsum('ij,ij->i', back, fv)
            back_t = back * df * amp[:, None]
            g_rate = float(np.sum(back_t * (time[frames] / 30.0)[None, :]))
            grad = np.concatenate([basis.T @ back_t.sum(1), 0.05 * basis.T @ g_amp, [g_rate]]) + reg * zv
            return cost, grad

        z = minimize(obj, z, jac=True, method='L-BFGS-B', options={'maxiter': 25, 'maxcor': 10}).x
        delay = basis @ z[:k]
        amp = 1.0 + 0.05 * (basis @ z[k:2 * k])
        loc = np.clip(delay[:, None] + (mid + time * (1.0 + z[2 * k] / 30.0))[None, :], 0.0, T - 1.000001)
        coeff = CubicSpline(t, reference, axis=1).c
        ii = loc.astype(int)
        dx = loc - ii
        a, b, c, d = coeff[:, ii, np.arange(N)[:, None]]
        prior = amp[:, None] * (((a * dx + b) * dx + c) * dx + d)

        G = B.T @ B + 2.0e-3 * np.eye(N) + 2e-4 * LtL
        dP = np.linalg.solve(G, B.T @ (target - B @ prior))
        P = prior + gaussian_filter1d(dP, 1.0, axis=1)
        P[:, :6] = 0.0
        P[:, -6:] = 0.0
        P -= P.mean(0, keepdims=True)
        return (P - low) / span
''')
PYEOF
