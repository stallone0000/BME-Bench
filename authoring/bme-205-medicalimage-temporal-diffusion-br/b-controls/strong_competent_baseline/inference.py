"""GPL-3.0. Adapted 2026-12-30 for float line integrals, positive polarity and calibration."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
import bolus_simulation as flow


def _residual_from_pair(reconstruction, original, boost=0.5):
    diff = reconstruction.astype(float) - original.astype(float)
    return np.clip(diff / boost, 0, 255)


def response(c):
    h, w = c['ref'].shape
    return csr_matrix((c['value'], (c['pixel'], c['node'])),
                      shape=(h*w, len(c['tree'])))


def fields(c):
    y, x = np.indices(c['ref'].shape, dtype=float)
    u = 2*x/(x.shape[1]-1) - 1
    v = 2*y/(x.shape[0]-1) - 1
    return np.array([y, x]), np.array([np.ones_like(u), u, v, u*v, np.cos(np.pi*u)*np.cos(np.pi*v)])


def render(c, q, warp, shift):
    t0, curves = flow.propagate(c, q)
    pos, basis = fields(c)
    proj = (response(c) @ curves.T).T.reshape(c['cine'].shape)
    bg, vessels = [], []
    for img, a, d in zip(proj, warp, shift):
        coords = pos + (a @ basis.reshape(5, -1)).reshape(pos.shape)
        bg.append(map_coordinates(c['ref'], coords, order=1, mode='nearest'))
        vessels.append(map_coordinates(img, pos-d[:, None, None], order=1, mode='grid-constant', cval=0.))
    bg = np.array(bg)
    residual = _residual_from_pair(bg, bg - q[-1]*np.array(vessels))
    return bg, residual, curves


def predict_sequence(case):
    q, warp, shift = estimate(case, flow.fit)
    return q, warp, shift, *render(case, q, warp, shift)


# === extension ===
from scipy.optimize import minimize as _minimize


def _scatter_basis(H, W):
    y, x = np.indices((H, W), dtype=np.float64)
    u = 2.0 * x / max(W - 1, 1) - 1.0
    v = 2.0 * y / max(H - 1, 1) - 1.0
    S = np.stack([
        np.ones((H, W)), u, v, u * v, u * u, v * v,
        np.cos(0.5 * np.pi * u) * np.cos(0.5 * np.pi * v),
    ], axis=0)
    return S.reshape(S.shape[0], -1)


def _fit_warp_and_scatter(case, vessel_est=None, warp_init=None):
    T, H, W = case['cine'].shape
    ref = case['ref']
    cine = case['cine']
    sigma = max(float(case['sigma']), 1.0)
    pos, basis = fields(case)
    B_flat = basis.reshape(5, -1)
    S_flat = _scatter_basis(H, W)
    n_s = S_flat.shape[0]
    gy, gx = np.gradient(ref)

    warp = np.zeros((T, 2, 5), dtype=np.float64)
    scatter = np.zeros((T, H, W), dtype=np.float64)
    bg = np.zeros((T, H, W), dtype=np.float64)

    for t in range(T):
        target = cine[t] if vessel_est is None else (cine[t] + vessel_est[t])
        w = np.zeros((2, 5), dtype=np.float64) if warp_init is None else warp_init[t].copy()
        sc = np.zeros(n_s, dtype=np.float64)
        for _ in range(6):
            coords = pos + (w @ B_flat).reshape(pos.shape)
            warped = map_coordinates(ref, coords, order=1, mode='nearest')
            wy = map_coordinates(gy, coords, order=1, mode='nearest')
            wx = map_coordinates(gx, coords, order=1, mode='nearest')
            s_img = (sc @ S_flat).reshape(H, W)
            res = (target - warped - s_img).ravel()

            delta = 2.0 * sigma
            wt = np.ones_like(res)
            neg = res < -delta
            pos_out = res > 3.0 * sigma
            wt[neg] = delta / np.maximum(-res[neg], delta)
            wt[pos_out] = (3.0 * sigma) / np.maximum(res[pos_out], 3.0 * sigma)
            sw = np.sqrt(wt)

            J_w = np.vstack([wy.ravel()[None, :] * B_flat, wx.ravel()[None, :] * B_flat]).T
            J = np.hstack([J_w, S_flat.T])
            Jw = J * sw[:, None]
            rw = res * sw
            A = Jw.T @ Jw + 1e-3 * np.eye(10 + n_s)
            step = np.linalg.solve(A, Jw.T @ rw)
            w = np.clip(w + step[:10].reshape(2, 5), -5.0, 5.0)
            sc = sc + step[10:]

        warp[t] = w
        scatter[t] = (sc @ S_flat).reshape(H, W)
        coords = pos + (w @ B_flat).reshape(pos.shape)
        bg[t] = map_coordinates(ref, coords, order=1, mode='nearest')

    # Respiratory 1st + 2nd harmonic projection (competent prior, misses frame jitter)
    if T >= 8:
        pr = case['phase'][:, 0]
        X_h = np.column_stack([np.ones(T), np.cos(pr), np.sin(pr), np.cos(2.0 * pr), np.sin(2.0 * pr)])
        for ax in range(2):
            for k in range(5):
                coef, *_ = np.linalg.lstsq(X_h, warp[:, ax, k], rcond=None)
                warp[:, ax, k] = np.clip(X_h @ coef, -5.0, 5.0)
        for t in range(T):
            coords = pos + (warp[t] @ B_flat).reshape(pos.shape)
            bg[t] = map_coordinates(ref, coords, order=1, mode='nearest')

    return warp, bg, scatter


def _estimate_harmonic_shift(case, deficit, proj_pred, shift_init=None):
    T, H, W = case['cine'].shape
    pos, _ = fields(case)
    sigma = max(float(case['sigma']), 1.0)
    delta = 2.5 * sigma
    pr = case['phase'][:, 0]
    pc = case['phase'][:, 1]
    X = np.column_stack([np.ones(T), np.cos(pr), np.sin(pr), np.cos(pc), np.sin(pc)])
    n_c = X.shape[1]

    if np.max(proj_pred) < 1e-4:
        return np.zeros((T, 2), dtype=np.float64)

    # Precompute spatial gradients of proj_pred per frame
    gy_all = np.zeros_like(proj_pred)
    gx_all = np.zeros_like(proj_pred)
    for t in range(T):
        gy_all[t], gx_all[t] = np.gradient(proj_pred[t])

    if shift_init is None:
        # Quick coarse integer shift search per frame via correlation on active frames, then project to harmonics
        raw_s = np.zeros((T, 2), dtype=np.float64)
        for t in range(T):
            if np.max(proj_pred[t]) < 3.0:
                continue
            best_v = np.inf
            best_d = (0.0, 0.0)
            for dy in range(-4, 5, 2):
                for dx in range(-4, 5, 2):
                    sh = map_coordinates(proj_pred[t], pos - np.array([dy, dx])[:, None, None], order=1, mode='grid-constant', cval=0.0)
                    err = sh - deficit[t]
                    val = float(np.mean(np.minimum(err * err, (3.0 * sigma) ** 2)))
                    if val < best_v:
                        best_v = val
                        best_d = (float(dy), float(dx))
            raw_s[t] = best_d
        w_t = np.max(proj_pred, axis=(1, 2))
        w_t = np.where(w_t > 3.0, w_t, 1e-3)
        sw = np.sqrt(w_t)
        cy, *_ = np.linalg.lstsq(X * sw[:, None], raw_s[:, 0] * sw, rcond=None)
        cx, *_ = np.linalg.lstsq(X * sw[:, None], raw_s[:, 1] * sw, rcond=None)
        params = np.concatenate([cy, cx])
    else:
        cy, *_ = np.linalg.lstsq(X, shift_init[:, 0], rcond=None)
        cx, *_ = np.linalg.lstsq(X, shift_init[:, 1], rcond=None)
        params = np.concatenate([cy, cx])

    for _ in range(7):
        sy = np.clip(X @ params[:n_c], -6.0, 6.0)
        sx = np.clip(X @ params[n_c:], -6.0, 6.0)
        H_mat = 1e-3 * np.eye(2 * n_c)
        g_vec = np.zeros(2 * n_c, dtype=np.float64)
        for t in range(T):
            if np.max(proj_pred[t]) < 1.0:
                continue
            d = np.array([sy[t], sx[t]])[:, None, None]
            sh = map_coordinates(proj_pred[t], pos - d, order=1, mode='grid-constant', cval=0.0)
            wy = -map_coordinates(gy_all[t], pos - d, order=1, mode='grid-constant', cval=0.0)
            wx = -map_coordinates(gx_all[t], pos - d, order=1, mode='grid-constant', cval=0.0)
            r = (deficit[t] - sh).ravel()
            ae = np.abs(r)
            wt = np.where(ae <= delta, 1.0, delta / np.maximum(ae, delta))
            # J_t = [wy * X[t], wx * X[t]]
            w_yy = float(np.sum(wt * wy.ravel() * wy.ravel()))
            w_xx = float(np.sum(wt * wx.ravel() * wx.ravel()))
            w_yx = float(np.sum(wt * wy.ravel() * wx.ravel()))
            g_y = float(np.sum(wt * wy.ravel() * r))
            g_x = float(np.sum(wt * wx.ravel() * r))
            xt = X[t]
            outer = np.outer(xt, xt)
            H_mat[:n_c, :n_c] += w_yy * outer
            H_mat[n_c:, n_c:] += w_xx * outer
            H_mat[:n_c, n_c:] += w_yx * outer
            H_mat[n_c:, :n_c] += w_yx * outer
            g_vec[:n_c] += g_y * xt
            g_vec[n_c:] += g_x * xt
        step = np.linalg.solve(H_mat, g_vec)
        params = params + np.clip(step, -1.5, 1.5)

    sy = np.clip(X @ params[:n_c], -6.0, 6.0)
    sx = np.clip(X @ params[n_c:], -6.0, 6.0)
    return np.column_stack([sy, sx]).astype(np.float64)


def estimate(case, fit):
    T, H, W = case['cine'].shape
    pos, _ = fields(case)
    R = response(case)

    warp, bg, scatter = _fit_warp_and_scatter(case, vessel_est=None)
    deficit = bg + scatter - case['cine']

    q = fit(case, deficit)
    _, curves = flow.propagate(case, q)
    proj = q[-1] * (R @ curves.T).T.reshape(T, H, W)

    shift = _estimate_harmonic_shift(case, deficit, proj)
    unshifted = np.zeros_like(deficit)
    for t in range(T):
        unshifted[t] = map_coordinates(deficit[t], pos + shift[t][:, None, None], order=1, mode='nearest')

    q = fit(case, unshifted, q_init=q)
    _, curves = flow.propagate(case, q)
    proj = q[-1] * (R @ curves.T).T.reshape(T, H, W)

    vessel_est = np.zeros_like(deficit)
    for t in range(T):
        vessel_est[t] = map_coordinates(proj[t], pos - shift[t][:, None, None], order=1, mode='grid-constant', cval=0.0)
    warp, bg, scatter = _fit_warp_and_scatter(case, vessel_est=vessel_est, warp_init=warp)
    deficit = bg + scatter - case['cine']

    shift = _estimate_harmonic_shift(case, deficit, proj, shift_init=shift)
    for t in range(T):
        unshifted[t] = map_coordinates(deficit[t], pos + shift[t][:, None, None], order=1, mode='nearest')
    q = fit(case, unshifted, q_init=q)

    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
