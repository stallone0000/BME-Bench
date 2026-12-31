#!/usr/bin/env bash
# Control 4: Strong Competent Baseline (robust IRLS/temporal conditioning + global shift/stretch/amplitude alignment + spatial-Laplacian update)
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
        from scipy.optimize import minimize
        from scipy.spatial.distance import cdist
        if span == 0.0:
            return np.zeros_like(u)
        if not hasattr(Denoiser, '_svd_cache'):
            Denoiser._svd_cache = {}
            Denoiser._lap_cache = {}
        key_a = A.tobytes()[:64]
        if key_a not in Denoiser._svd_cache:
            Denoiser._svd_cache[key_a] = np.linalg.svd(A, full_matrices=False)
        U, s, Vt = Denoiser._svd_cache[key_a]
        key_p = points.tobytes()[:64]
        if key_p not in Denoiser._lap_cache:
            D = cdist(points, points)
            W = np.exp(-0.5 * (D / 8.0) ** 2)
            np.fill_diagonal(W, 0.0)
            L = np.diag(W.sum(1)) - W
            Denoiser._lap_cache[key_p] = L
        L = Denoiser._lap_cache[key_p]

        h = u * span + low
        N, T = h.shape
        lam = 2e-6
        f = (s / (s ** 2 + lam)) * (1.0 + lam / (s ** 2 + lam))
        keep = s >= 5e-4 * s[0]
        y_rec = U[:, keep] @ ((Vt[keep] @ h) / f[keep, None])

        t = np.arange(T, dtype=np.float64)
        t_mid = 0.5 * (T - 1)
        AR = A @ reference
        cs_AR = CubicSpline(t, AR.T, axis=0, bc_type='clamped', extrapolate=False)
        c_AR = np.transpose(cs_AR.c, (0, 2, 1)).copy()

        def eval_c(c, t_src):
            nn, tm1 = c.shape[1], c.shape[2]
            valid = (t_src >= 0.0) & (t_src <= tm1)
            ts = np.clip(t_src, 0.0, tm1 - 1e-12)
            idx = np.clip(np.floor(ts).astype(np.int64), 0, tm1 - 1)
            dx = ts - idx
            rows = np.arange(nn)[:, None]
            val = ((c[0, rows, idx] * dx + c[1, rows, idx]) * dx + c[2, rows, idx]) * dx + c[3, rows, idx]
            return np.where(valid, val, 0.0)

        best = (np.inf, 0.0, 1.0)
        for st in [0.88, 0.94, 1.0, 1.06, 1.12]:
            for dt in np.linspace(-10.0, 10.0, 21):
                ts = np.broadcast_to(t_mid + (t[None, :] - t_mid - dt) / st, AR.shape)
                AR_s = eval_c(c_AR, ts)
                alpha = np.sum(AR_s * y_rec) / (np.sum(AR_s ** 2) + 1e-12)
                loss = float(np.sum((alpha * AR_s - y_rec) ** 2))
                if loss < best[0]:
                    best = (loss, dt, st)

        def obj(p):
            dt, st = p
            if st < 0.75 or st > 1.30:
                return 1e12
            ts = np.broadcast_to(t_mid + (t[None, :] - t_mid - dt) / st, AR.shape)
            AR_s = eval_c(c_AR, ts)
            alpha = np.sum(AR_s * y_rec) / (np.sum(AR_s ** 2) + 1e-12)
            return float(np.sum((alpha * AR_s - y_rec) ** 2))

        res = minimize(obj, [best[1], best[2]], method='Nelder-Mead', options={'xatol': 0.05, 'fatol': 1e-4, 'maxiter': 70})
        dt_opt, st_opt = res.x
        cs_ref = CubicSpline(t, reference.T, axis=0, bc_type='clamped', extrapolate=False)
        c_ref = np.transpose(cs_ref.c, (0, 2, 1)).copy()
        ts = np.broadcast_to(t_mid + (t[None, :] - t_mid - dt_opt) / st_opt, reference.shape)
        R_al = eval_c(c_ref, ts)
        AR_al = A @ R_al
        alpha = np.sum(AR_al * y_rec) / (np.sum(AR_al ** 2) + 1e-12)
        R_al *= alpha
        R_al[:, :6] = 0.0
        R_al[:, -6:] = 0.0
        R_al -= R_al.mean(0, keepdims=True)

        G = A.T @ A + 2.0e-3 * np.eye(N) + 2e-4 * (L.T @ L)
        dP = np.linalg.solve(G, A.T @ (y_rec - A @ R_al))
        P = R_al + dP
        P[:, :6] = 0.0
        P[:, -6:] = 0.0
        P -= P.mean(0, keepdims=True)
        return (P - low) / span
''')
PYEOF
