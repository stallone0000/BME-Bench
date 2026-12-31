# Control 4: Strong Competent Baseline (bug-free classical full pipeline)
# - Robust RANSAC + IRLS 6-DOF affine-z setup pose from bony landmarks
# - 2D eccentric mid-slab ring-axis estimation + harmonic subtraction (WITHOUT axial tilt dcx/dcy)
# - 1D Gaussian-PSF tissue + nominal-mask shell fit (WITHOUT yielding-contact coupling)
# - Exact inverse rigid polygon back-projection into planning coordinates
# - Spatial Gaussian smoothing + causal history EWMA inpainting for missing sectors
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr


def _scb_pose(case):
    z, a = case['plan'].shape
    x, y, hz = case['anchors'].T
    u = hz * (2.0 / max(3.0 * (z - 1), 1.0)) - 1.0
    o = np.ones_like(x)
    b = np.zeros_like(x)
    M = np.stack([
        np.stack([o, b, -y, u, b, -u * y], -1),
        np.stack([b, o, x, b, u, u * x], -1),
    ], 1)
    d = case['bone'][0]
    rng = np.random.default_rng(777)
    idx = rng.integers(0, 8, (64, 6)) + (np.arange(6) // 2) * 8
    L = M[idx].reshape(len(idx), 12, 6)
    Lt = L.transpose(0, 2, 1)
    par = np.linalg.solve(Lt @ L + 0.002 * np.eye(6), Lt @ d[idx].reshape(len(idx), 12, 1))[:, :, 0]
    err = ((par @ M.reshape(-1, 6).T - d.ravel()).reshape(len(idx), 24, 2) ** 2).sum(-1)
    p = par[np.minimum(err, 0.45 ** 2).sum(1).argmin()].copy()
    for cutoff in (0.50, 0.40, 0.35):
        r = p[2] + u * p[5]
        sn, cs = np.sin(r), np.cos(r)
        off = np.stack([(cs - 1.0) * x - sn * y, (cs - 1.0) * y + sn * x], -1)
        resid = d - off - p[:2] - u[:, None] * p[3:5]
        M[:, :, 2] = np.stack([-sn * x - cs * y, cs * x - sn * y], -1)
        M[:, :, 5] = u[:, None] * M[:, :, 2]
        w = 1.0 / (1.0 + (np.linalg.norm(resid, axis=1) / cutoff) ** 4)
        mt = (M * w[:, None, None]).reshape(-1, 6).T
        p += np.linalg.solve(mt @ M.reshape(-1, 6) + 1e-6 * np.eye(6), mt @ resid.ravel())
    u_sl = np.linspace(-1.0, 1.0, z)
    return p[0] + u_sl * p[3], p[1] + u_sl * p[4], p[2] + u_sl * p[5]


def _scb_remove_rings_2d(case):
    # Competent 2D eccentric mid-slab ring estimator (neglects axial axis tilt dcx, dcy)
    plan = case['plan']
    hu = case['hu'][0]
    off = case['offset']
    z, a = plan.shape
    theta = 2.0 * np.pi * np.arange(a) / a
    dirs = np.stack([np.cos(theta), np.sin(theta)], -1)
    ok = np.isfinite(hu[..., 0])
    sel = np.r_[0:7, 26:33]
    h = np.nan_to_num(hu[..., sel], nan=0.0).reshape(z, a, 2, 7)
    h = (h - h.mean(-1, keepdims=True)).reshape(z, a, 14)

    freqs = np.arange(0.50, 1.98, 0.06)
    X = np.exp(-1j * off[sel, None] * freqs)
    spec = (h.reshape(-1, 14) @ X).reshape(z, a, -1) * np.exp(-1j * plan[..., None] * freqs)
    S = spec.sum(0)
    S /= np.linalg.norm(S) + 1e-10
    grid = np.arange(-3.6, 3.61, 0.6)
    trial = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    ph = np.exp(1j * (trial @ dirs.T)[..., None] * freqs)
    energy = np.abs(np.einsum('af,naf->nf', S, ph)) ** 2
    cx0, cy0 = trial[energy.sum(1).argmax()]

    along = cx0 * dirs[:, 0] + cy0 * dirs[:, 1]
    trans = cx0 * dirs[:, 1] - cy0 * dirs[:, 0]
    v = plan - along[None, :]
    origin = v + trans[None, :] ** 2 / (2.0 * v)
    r_sel = (origin[..., None] + off[sel]).ravel()
    y_sel = h.ravel()
    w_sel = np.repeat(ok, 14, axis=1).ravel().astype(float)

    idx_bin = np.rint(10.0 * (r_sel - r_sel.min())).astype(int)
    n_fft = 8192
    f_grid = np.fft.rfftfreq(n_fft, 0.1) * 2.0 * np.pi
    valid_f = (f_grid > 0.48) & (f_grid < 1.96)

    res = y_sel.copy()
    picked = []
    cols = []
    for _ in range(4):
        hist = np.bincount(idx_bin, weights=res * w_sel)
        pwr = np.abs(np.fft.rfft(hist, n_fft)) ** 2
        pwr = np.where(valid_f, pwr, 0.0)
        for pf in picked:
            pwr = np.where(np.abs(f_grid - pf) < 0.18, 0.0, pwr)
        f_best = float(f_grid[pwr.argmax()])
        picked.append(f_best)
        c_full = np.cos(f_best * (origin[..., None] + off[sel])).reshape(z, a, 2, 7)
        s_full = np.sin(f_best * (origin[..., None] + off[sel])).reshape(z, a, 2, 7)
        c_full = (c_full - c_full.mean(-1, keepdims=True)).ravel()
        s_full = (s_full - s_full.mean(-1, keepdims=True)).ravel()
        cols.extend([c_full, s_full])
        B = np.column_stack(cols)
        Bw = B * w_sel[:, None]
        coef = np.linalg.solve(Bw.T @ B + 10.0 * np.eye(B.shape[1]), Bw.T @ y_sel)
        res = y_sel - B @ coef

    out = hu.copy()
    r_all = origin[..., None] + off[None, None, :]
    for j, f_best in enumerate(picked):
        out -= coef[2 * j] * np.cos(f_best * r_all) + coef[2 * j + 1] * np.sin(f_best * r_all)
    return out


def recover(case):
    plan = case['plan']
    mask = case['mask']
    plastic = case['plastic']
    thick = float(case['thickness'])
    sigma = float(case['sigma'][0])
    off = case['offset']
    z, a = plan.shape

    hu_corr = _scb_remove_rings_2d(case)
    ok = np.isfinite(hu_corr[..., 0])
    v = 1.0 + np.nan_to_num(hu_corr, nan=-1000.0) / 1000.0

    w_ok = gaussian_filter(ok.astype(float), sigma=(1.4, 1.4), mode=('reflect', 'wrap')).clip(0.02)
    lo = gaussian_filter(v[..., -7:].mean(-1) * ok, sigma=(1.4, 1.4), mode=('reflect', 'wrap')) / w_ok
    hi = gaussian_filter(v[..., :5].mean(-1) * ok, sigma=(1.4, 1.4), mode=('reflect', 'wrap')) / w_ok
    v = (v - lo[..., None]) / np.clip(hi - lo, 0.75, 1.25)[..., None]

    # Fixed nominal-mask Gaussian-PSF shell subtraction (ignores yielding shell contact!)
    m_off = (mask - plan)[..., None]
    shell = plastic[..., None] * (ndtr((m_off + thick - off) / sigma) - ndtr((m_off - off) / sigma))
    clean = v - shell

    k = np.argmax(np.cumsum(clean - 0.5, axis=-1), axis=-1).clip(0, len(off) - 2)
    h2 = np.take_along_axis(clean, k[..., None] + np.arange(2), axis=-1)
    edge = off[k] + np.clip((h2[..., 0] - 0.5) / np.clip(h2[..., 0] - h2[..., 1], 0.02, None), 0.0, 1.0)
    inv_s = 1.0 / sigma
    for _ in range(3):
        x = (edge[..., None] - off[None, None, :]) * inv_s
        pred = ndtr(x)
        grad = np.exp(-0.5 * x * x) / (np.sqrt(2.0 * np.pi) * sigma)
        num = np.sum((clean - pred) * grad, axis=-1)
        den = np.sum(grad * grad, axis=-1) + 0.02
        edge = np.clip(edge + np.clip(num / den, -1.0, 1.0), -15.0, 15.0)

    dx, dy, yaw = _scb_pose(case)
    angle = 2.0 * np.pi * np.arange(a) / a
    co, si = np.cos(angle), np.sin(angle)
    rad = plan + edge
    xp = rad * co[None, :] - dx[:, None]
    yp = rad * si[None, :] - dy[:, None]
    q = (np.arctan2(yp * co[None, :] - xp * si[None, :], xp * co[None, :] + yp * si[None, :]) - yaw[:, None]) * a / (2.0 * np.pi)
    j0 = np.floor(q).astype(int)
    t = q - j0
    left = (np.arange(a)[None, :] + j0) % a + a * np.arange(z)[:, None]
    right = (np.arange(a)[None, :] + j0 + 1) % a + a * np.arange(z)[:, None]
    step = 2.0 * np.pi / a
    base = np.sin(step) / (np.sin((1.0 - t) * step) / plan.ravel()[left] + np.sin(t * step) / plan.ravel()[right])
    d_plan = np.hypot(xp, yp) - base

    wt_sc = (np.bincount(left.ravel(), ((1.0 - t) * ok).ravel(), minlength=plan.size)
             + np.bincount(right.ravel(), (t * ok).ravel(), minlength=plan.size)).reshape(z, a)
    val_sc = (np.bincount(left.ravel(), ((1.0 - t) * ok * d_plan).ravel(), minlength=plan.size)
              + np.bincount(right.ravel(), (t * ok * d_plan).ravel(), minlength=plan.size)).reshape(z, a)
    raw = val_sc / np.clip(wt_sc, 0.05, None)
    ok_p = wt_sc > 0.45

    w_sm = gaussian_filter(ok_p.astype(float), sigma=(1.1, 1.1), mode=('reflect', 'wrap'))
    sm = gaussian_filter(raw * ok_p, sigma=(1.1, 1.1), mode=('reflect', 'wrap')) / np.clip(w_sm, 0.01, None)
    hist = case['history']
    if len(hist) > 0:
        prior = hist[-1] - plan
    else:
        prior = np.zeros_like(plan)
    w_wide = gaussian_filter(ok_p.astype(float), sigma=(2.5, 2.5), mode=('reflect', 'wrap'))
    sm_wide = prior + gaussian_filter((raw - prior) * ok_p, sigma=(2.5, 2.5), mode=('reflect', 'wrap')) / np.clip(w_wide, 0.01, None)
    blend = np.clip(w_sm * 2.5, 0.0, 1.0)
    delta_out = blend * sm + (1.0 - blend) * sm_wide
    return np.clip(plan + delta_out, 20.0, 120.0)[None, :, :]
