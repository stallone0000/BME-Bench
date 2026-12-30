"""Role B independent reference client (not shipped)."""
import numpy as np
from scipy.special import expit, ndtr
import bscore


def _hess(case, G, prep):
    V = bscore.radii(case, G)
    rr = prep['rr']
    Z = (V[..., None] - rr) / 1.25
    s = expit(Z)
    c = 0.5 * np.sum(prep['w'][None] * s * (1 - s), -1) / 1.5625  # h,n,a,j
    x = case['x'].reshape(-1, 13)
    delta = case['remote'] - case['local']
    cnt = V[0].size
    H = np.zeros((2, 2, 13, 2, 2, 13))
    for j in range(2):
        J = [delta[h, j][None] * x for h in range(2)]
        for h in range(2):
            ch = c[h, :, :, j].reshape(-1)
            H[h, j, :, h, j, :] = (J[h] * ch[:, None]).T @ J[h] + 0.04 / cnt * J[h].T @ J[h] + 0.024 * np.eye(13)
        cross = -0.04 / cnt * J[0].T @ J[1]
        H[0, j, :, 1, j, :] = cross
        H[1, j, :, 0, j, :] = cross.T
    return H.reshape(52, 52)


def calibrate(case):
    prep = bscore.prepare(case)
    G = np.full((2, 2, 13), 0.6)
    f, g = bscore.objective(case, G, prep)
    for it in range(200):
        gf = g.reshape(-1)
        Gf = G.reshape(-1)
        act = ((Gf <= 0) & (gf > 0)) | ((Gf >= 1) & (gf < 0))
        free = ~act
        if np.max(np.abs(Gf - np.clip(Gf - gf, 0, 1))) < 1e-12:
            break
        H = _hess(case, G, prep)
        step = np.zeros(52)
        Hf = H[np.ix_(free, free)] + 1e-12 * np.eye(free.sum())
        step[free] = -np.linalg.solve(Hf, gf[free])
        t = 1.0
        while True:
            Gn = np.clip(Gf + t * step, 0, 1).reshape(2, 2, 13)
            fn, gn = bscore.objective(case, Gn, prep)
            if fn <= f + 1e-4 * np.dot(gf, Gn.reshape(-1) - Gf) or t < 1e-10:
                break
            t *= 0.5
        G, f, g = Gn, fn, gn
    return G


def _edge_fit(y, prior, sigma, lo, hi, cres, R, span=5.0, step=0.04):
    """y: (A,R) latent channel; prior: (A,) radii. Returns estimates and quality."""
    A = y.shape[0]
    r = np.arange(R) + 0.5
    grid = np.arange(-span, span + 1e-9, step)
    Tc = prior[:, None] + grid[None]  # A,K
    mask = ((r[None] >= prior[:, None] - lo) & (r[None] <= prior[:, None] + hi)).astype(float)  # A,R
    rc = (r[None] - prior[:, None]) / 8.0
    bas = [np.ones((A, 1, R)), np.broadcast_to(rc[:, None], (A, 1, R))]
    stepb = ndtr((Tc[..., None] - r) / sigma)  # A,K,R
    B = list(bas + [stepb])
    if cres:
        B.append(np.exp(-0.5 * ((r - Tc[..., None] - 4.0) / 2.0) ** 2))
    B = np.stack(np.broadcast_arrays(*B), -1)  # A,K,R,nb
    Bw = B * mask[:, None, :, None]
    Gm = np.einsum('akrb,akrc->akbc', Bw, B) + 1e-9 * np.eye(B.shape[-1])
    rhs = np.einsum('akrb,ar->akb', Bw, y)
    coef = np.linalg.solve(Gm, rhs[..., None])[..., 0]
    yy = np.sum(mask * y * y, 1)
    sse = yy[:, None] - np.einsum('akb,akb->ak', coef, rhs)
    k = np.argmin(sse, 1)
    kk = np.clip(k, 1, len(grid) - 2)
    s0, s1, s2 = (sse[np.arange(A), kk - 1], sse[np.arange(A), kk], sse[np.arange(A), kk + 1])
    den = s0 - 2 * s1 + s2
    d = np.where(den > 0, 0.5 * (s0 - s2) / np.where(den > 0, den, 1), 0.0)
    est = prior + grid[kk] + np.clip(d, -1, 1) * step
    nobs = mask.sum(1)
    sig2 = np.maximum(s1, 1e-12) / np.maximum(nobs - B.shape[-1] - 1, 1)
    curv = np.maximum(den, 1e-12) / step ** 2 / 2.0
    var = sig2 / curv
    amp = coef[np.arange(A), kk, 2]
    bad = (amp <= 0) | (k == 0) | (k == len(grid) - 1)
    var = np.where(bad, 1e6, var)
    return est, var


def _bounds(case):
    lab = case['labels']
    R = lab.shape[-1]
    rr = np.arange(R) + 0.5
    lo = np.max(np.where(lab == 1, rr + 0.05, 1.0), -1)
    hi = np.min(np.where(lab == 0, rr - 0.05, R - 1.0), -1)
    lo = np.maximum(lo, 1.0)
    hi = np.minimum(hi, R - 1.0)
    return lo, hi


def project(P, lo, hi, margin=1e-7):
    lo = lo + margin
    hi = hi - margin
    P = np.clip(P, lo, hi)
    d, c = P[..., 0].copy(), P[..., 1].copy()
    gap = 2.0 + 2 * margin
    viol = d - c < gap
    if viol.any():
        # minimize (d-d0)^2+(c-c0)^2 s.t. d-c=gap, bounds -> 1D in mid
        m = 0.5 * (d + c)
        lo_m = np.maximum(lo[..., 0] - gap / 2, lo[..., 1] + gap / 2)
        hi_m = np.minimum(hi[..., 0] - gap / 2, hi[..., 1] + gap / 2)
        m = np.clip(m, lo_m, hi_m)
        d = np.where(viol, m + gap / 2, d)
        c = np.where(viol, m - gap / 2, c)
    return np.stack([d, c], -1)


def refine(case, W, notch=True, joint=True, cres=True, unmix=True, feat=True, mode='param', smooth=2.0, diag=None):
    V = bscore.radii(case, W)
    P0 = 0.78 * V[0] + 0.22 * V[1]
    img = case['image']
    N, A, R, _ = img.shape
    if unmix:
        lat = np.einsum('kc,narc->nark', np.linalg.inv(case['mixing']), img)
    else:
        lat = img
    sig = case['sigma']
    est = np.zeros_like(P0)
    var = np.zeros_like(P0)
    for n in range(N):
        est[n, :, 0], var[n, :, 0] = _edge_fit(lat[n, ..., 0], P0[n, :, 0], sig[0], 8, 11, cres, R)
        est[n, :, 1], var[n, :, 1] = _edge_fit(lat[n, ..., 1], P0[n, :, 1], sig[1], 8, 8, False, R)
    res = est - P0
    if diag is not None:
        diag.append(est)
    if mode != 'param':
        D = res.copy()
        if mode == 'smooth':
            from scipy.ndimage import median_filter, gaussian_filter1d
            wv = 1.0 / np.maximum(var, 1e-4)
            bad = var > 1e3
            Dm = median_filter(np.where(bad, 0, res), size=(1, 5, 1), mode='wrap')
            D = np.where(bad, Dm, res)
            D = median_filter(D, size=(1, 3, 1), mode='wrap')
            D = gaussian_filter1d(D, smooth, axis=1, mode='wrap')
        lo, hi = _bounds(case)
        P = project(P0 + D, lo, hi)
        return P - P0
    th = np.arange(A) * 2 * np.pi / A
    harm = np.stack([np.sin(th), np.cos(th), np.sin(2 * th), np.cos(2 * th)], -1)
    # design: per eye/region offsets, per eye common (or per region) harmonics, sitewide feature terms
    cols = []
    nobs = N * A * 2
    rows_n = np.repeat(np.arange(N), A * 2)
    rows_a = np.tile(np.repeat(np.arange(A), 2), N)
    rows_j = np.tile(np.arange(2), N * A)
    X = []
    for n in range(N):
        for j in range(2):
            X.append(((rows_n == n) & (rows_j == j)).astype(float))
    for n in range(N):
        for m in range(4):
            if joint:
                X.append((rows_n == n) * harm[rows_a, m])
            else:
                for j in range(2):
                    X.append((rows_n == n) * (rows_j == j) * harm[rows_a, m])
    if feat:
        xf = case['x'][rows_n, rows_a]
        for j in range(2):
            for k in range(1, 13):
                X.append((rows_j == j) * xf[:, k])
    X = np.stack(X, -1)
    y = res.reshape(-1)
    v = var.reshape(-1)
    wt = 1.0 / np.maximum(v, 1e-4)
    for it in range(8):
        beta = np.linalg.solve((X * wt[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]), (X * wt[:, None]).T @ y)
        e = y - X @ beta
        s = np.sqrt(np.maximum(v, 1e-4))
        z = np.abs(e) / s
        wt = (1.0 / np.maximum(v, 1e-4)) * np.minimum(1.0, 2.5 / np.maximum(z, 1e-9))
    fit = (X @ beta).reshape(N, A, 2)
    D = fit.copy()
    if notch:
        e = (res - fit)[..., 1]
        sd = np.sqrt(np.minimum(var[..., 1], 1.0))
        k = np.array([0.25, 0.5, 0.25])
        wv = 1 / sd ** 2
        num = sum(k[i] * np.roll(e * wv, i - 1, 1) for i in range(3))
        den = sum(k[i] * np.roll(wv, i - 1, 1) for i in range(3))
        es = num / den
        ss = np.sqrt(1 / den * 0.375)
        thr = 2.0 * ss
        D[..., 1] += np.sign(es) * np.maximum(np.abs(es) - thr, 0) * 1.0
    lo, hi = _bounds(case)
    P = project(P0 + D, lo, hi)
    return P - P0
