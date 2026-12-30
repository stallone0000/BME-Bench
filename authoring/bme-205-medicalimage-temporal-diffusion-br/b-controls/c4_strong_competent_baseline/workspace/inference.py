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

from scipy.ndimage import sobel

def _fit_warp_and_scatter(case):
    ref = case["ref"]
    cine = case["cine"]
    T, H, W = cine.shape
    pos, basis = fields(case)
    B5 = basis.reshape(5, -1)  # (5, HW)
    u = basis[1].ravel()
    v = basis[2].ravel()
    # 6-term quadratic scatter basis (1, u, v, u^2, uv, v^2)
    S_mat = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)  # (HW, 6)

    # Precompute spatial gradients of ref
    gy, gx = np.gradient(ref)

    warp = np.zeros((T, 2, 5), dtype=np.float64)
    scatter = np.zeros((T, H, W), dtype=np.float64)
    bg_est = np.zeros((T, H, W), dtype=np.float64)

    for t in range(T):
        # Coarse translation init on integer grid using robust median abs diff
        img = cine[t]
        img_zm = img - np.median(img)
        ref_zm = ref - np.median(ref)
        best_e = np.inf
        best_d = (0.0, 0.0)
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                coords0 = pos + np.array([[[dy]], [[dx]]], dtype=np.float64)
                wref = map_coordinates(ref_zm, coords0, order=1, mode="nearest")
                err = float(np.median(np.abs(img_zm - wref)))
                if err < best_e:
                    best_e = err
                    best_d = (float(dy), float(dx))
        a = np.zeros((2, 5), dtype=np.float64)
        a[0, 0] = best_d[0]
        a[1, 0] = best_d[1]
        sc = np.zeros(6, dtype=np.float64)

        # Huber IRLS Gauss-Newton jointly solving 10 warp + 6 scatter params per frame
        for it in range(10):
            coords = pos + (a @ B5).reshape(pos.shape)
            wref = map_coordinates(ref, coords, order=1, mode="nearest")
            wgy = map_coordinates(gy, coords, order=1, mode="nearest").ravel()
            wgx = map_coordinates(gx, coords, order=1, mode="nearest").ravel()
            r = (img - wref).ravel() - (S_mat @ sc)

            # Robust Huber weights (downweights dark vessel contrast & device shadows)
            mad = max(float(np.median(np.abs(r))) * 1.4826, 1.5)
            delta = 1.5 * mad
            abs_r = np.abs(r)
            w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
            # Downweight strongly negative residuals (vessels/devices) slightly more
            w = np.where(r < -2.0 * mad, w * 0.25, w)

            # Design matrix: [wgy * B5.T, wgx * B5.T, S_mat]
            J = np.empty((H * W, 16), dtype=np.float64)
            J[:, 0:5] = wgy[:, None] * B5.T
            J[:, 5:10] = wgx[:, None] * B5.T
            J[:, 10:16] = S_mat
            JW = J * w[:, None]
            H_mat = JW.T @ J + 1e-4 * np.eye(16)
            g_vec = JW.T @ r
            step = np.linalg.solve(H_mat, g_vec)
            a[0] = np.clip(a[0] + 0.85 * step[0:5], -5.0, 5.0)
            a[1] = np.clip(a[1] + 0.85 * step[5:10], -5.0, 5.0)
            sc = sc + 0.85 * step[10:16]
            if np.max(np.abs(step[:10])) < 1e-3:
                break

        warp[t] = a
        coords = pos + (a @ B5).reshape(pos.shape)
        bg_est[t] = map_coordinates(ref, coords, order=1, mode="nearest")
        scatter[t] = (S_mat @ sc).reshape(H, W)

    # Smooth warp with respiratory harmonic regression (misses per-frame jitter slightly!)
    resp = case["phase"][:, 0]
    X_r1 = np.column_stack([np.ones(T), np.cos(resp), np.sin(resp)])
    X_r2 = np.column_stack([np.ones(T), np.cos(resp), np.sin(resp), np.cos(2 * resp), np.sin(2 * resp)])
    if T >= 8:
        for ax in range(2):
            c0, *_ = np.linalg.lstsq(X_r1, warp[:, ax, 0], rcond=None)
            warp[:, ax, 0] = np.clip(0.5 * warp[:, ax, 0] + 0.5 * (X_r1 @ c0), -5.0, 5.0)
            for k in range(1, 5):
                ck, *_ = np.linalg.lstsq(X_r2, warp[:, ax, k], rcond=None)
                warp[:, ax, k] = np.clip(0.3 * warp[:, ax, k] + 0.7 * (X_r2 @ ck), -5.0, 5.0)
        for t in range(T):
            coords = pos + (warp[t] @ B5).reshape(pos.shape)
            bg_est[t] = map_coordinates(ref, coords, order=1, mode="nearest")

    return warp, bg_est, scatter


def _estimate_vessel_shift(case, residual_dark):
    T, H, W = residual_dark.shape
    R = response(case)
    # Static vessel projection template (all nodes = 1)
    tmpl = np.asarray(R.sum(axis=1)).reshape(H, W)
    if tmpl.max() <= 1e-8 or T < 8:
        return np.zeros((T, 2), dtype=np.float64)
    pos, _ = fields(case)

    raw_shift = np.zeros((T, 2), dtype=np.float64)
    weights = np.zeros(T, dtype=np.float64)

    for t in range(T):
        obs = np.clip(residual_dark[t], 0.0, 120.0)
        best_s = -1e18
        best_d = (0.0, 0.0)
        # Coarse 1-pixel search in [-5, 5]
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                sh = map_coordinates(tmpl, pos - np.array([[[dy]], [[dx]]], dtype=np.float64),
                                     order=1, mode="grid-constant", cval=0.0)
                score = float(np.sum(obs * sh))
                if score > best_s:
                    best_s = score
                    best_d = (float(dy), float(dx))
        # Fine 0.25-pixel local search
        cy, cx = best_d
        for dy in np.linspace(cy - 0.75, cy + 0.75, 7):
            for dx in np.linspace(cx - 0.75, cx + 0.75, 7):
                sh = map_coordinates(tmpl, pos - np.array([[[dy]], [[dx]]], dtype=np.float64),
                                     order=1, mode="grid-constant", cval=0.0)
                score = float(np.sum(obs * sh))
                if score > best_s:
                    best_s = score
                    best_d = (float(dy), float(dx))
        raw_shift[t] = best_d
        weights[t] = max(best_s, 1e-3)

    # Regularize vessel shift with smooth respiratory + cardiac harmonics
    # (Standard competent 2-step approach — smooths over abrupt phase-independent jumps!)
    resp = case["phase"][:, 0]
    card = case["phase"][:, 1]
    X = np.column_stack([np.ones(T), np.cos(resp), np.sin(resp), np.cos(card), np.sin(card)])
    W_diag = np.sqrt(weights / max(weights.max(), 1e-6))
    shift = np.zeros((T, 2), dtype=np.float64)
    for ax in range(2):
        c, *_ = np.linalg.lstsq(X * W_diag[:, None], raw_shift[:, ax] * W_diag, rcond=None)
        shift[:, ax] = np.clip(X @ c, -6.0, 6.0)
    return shift


def estimate(case, fit):
    T, H, W = case["cine"].shape
    if float(np.std(case["ref"])) < 1e-6:
        # Constant-image smoke case
        warp = np.zeros((T, 2, 5), dtype=np.float64)
        shift = np.zeros((T, 2), dtype=np.float64)
        obs = np.zeros((T, H, W), dtype=np.float64)
        q = fit(case, obs)
        return q, warp, shift

    warp, bg_est, scatter = _fit_warp_and_scatter(case)
    residual_dark = bg_est + scatter - case["cine"]
    shift = _estimate_vessel_shift(case, residual_dark)

    # Unshift residual_dark back to reference vessel frame for transport fitting
    pos, _ = fields(case)
    obs_unshifted = np.zeros_like(residual_dark)
    for t in range(T):
        obs_unshifted[t] = map_coordinates(
            residual_dark[t], pos + shift[t][:, None, None],
            order=1, mode="grid-constant", cval=0.0
        )
    q = fit(case, obs_unshifted)
    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
