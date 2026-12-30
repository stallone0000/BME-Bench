"""Ultra-strong Round-1 competent baseline (strictly causal):
Uses 24-channel acoustic-gated RLS + polar star-shaped DP capsule contour tracing
(Round-0 winning radial paradigm adapted causally frame-by-frame) + causal EMA,
paired with DIS+quadratic+smooth flow (strong_r1_flow.py).
Still misses: non-rigid Huber-elasticity B-spline + stationary clutter rejection
in flow; arbitrary concave normal-band SDF + 3D anatomical-evolution de-biasing
+ clutter removal in repair.
"""
import numpy as np
import torch
from scipy import ndimage
from scipy.special import expit
from .engine import expand_features
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def _warp_s(arr, fl):
    return warp_image_with_flow(
        torch.from_numpy(arr[None, None].astype(np.float32)),
        torch.from_numpy(fl[None].astype(np.float32)),
    )[0, 0].numpy()


def _warp_c(arr, fl):
    return warp_feature_with_flow(
        torch.from_numpy(arr[None].astype(np.float32)),
        torch.from_numpy(fl[None].astype(np.float32)),
    )[0].numpy()


def _polar_capsule_sdf(img, logit):
    """Star-shaped polar radial contour trace (Round-0 paradigm made causal)."""
    h, w = img.shape
    y, x = np.indices((h, w), dtype=np.float64)
    p = expit(logit / 1.2)
    tot = max(float(p.sum()), 1.0)
    cx = float((x * p).sum() / tot)
    cy = float((y * p).sum() / tot)
    dx = x - cx
    dy = y - cy
    ax = max(2.0 * np.sqrt(float((dx * dx * p).sum() / tot)), 5.0)
    ay = max(2.0 * np.sqrt(float((dy * dy * p).sum() / tot)), 5.0)
    rad0 = np.sqrt(ax * ay)
    sx, sy = ax / rad0, ay / rad0

    low = ndimage.gaussian_filter(img.astype(np.float64), 4.5)
    echo = np.clip((img - low) / (low + 0.08), -0.8, 1.2)

    n_th = 128
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    rs = np.linspace(0.35 * rad0, 1.65 * rad0, 80)
    gx = cx + sx * np.cos(th)[:, None] * rs[None, :]
    gy = cy + sy * np.sin(th)[:, None] * rs[None, :]
    prof_e = ndimage.map_coordinates(echo, [gy, gx], order=1, mode="nearest")
    prof_l = ndimage.map_coordinates(logit, [gy, gx], order=1, mode="nearest")
    prof_e = ndimage.gaussian_filter1d(prof_e, 1.4, axis=0, mode="wrap")

    # Find crossing of logit=0 as prior radius
    r_prior = np.full(n_th, rad0)
    cross = np.argmax(prof_l < 0, axis=1)
    ok = cross > 0
    r_prior[ok] = rs[cross[ok]]
    score = prof_e - 0.025 * (rs[None, :] - r_prior[:, None]) ** 2
    best_r = rs[np.argmax(score, axis=1)]

    # Smooth with low-order star harmonics (order 6)
    ks = np.arange(1, 7)
    M = np.column_stack([np.ones(n_th), np.cos(th[:, None] * ks), np.sin(th[:, None] * ks)])
    pen = np.r_[0.0, (ks / 3.0) ** 4, (ks / 3.0) ** 4] * 1.2
    coef = np.linalg.solve(M.T @ M + np.diag(pen + 1e-4), M.T @ best_r)

    ux, uy = (x - cx) / sx, (y - cy) / sy
    ang = np.arctan2(uy, ux)
    dist = np.hypot(ux, uy)
    M_grid = np.concatenate([
        np.ones((h, w, 1)),
        np.cos(ang[..., None] * ks),
        np.sin(ang[..., None] * ks),
    ], axis=-1)
    return (M_grid @ coef - dist).astype(np.float64)


def repair(images, teacher, restored, features, flow):
    n, h, w = images.shape
    if min(h, w) < 14:
        return expit(0.5 * (teacher + restored)).astype(np.float32)

    Phi_all = expand_features(
        torch.from_numpy(images.astype(np.float32)),
        torch.from_numpy(features.astype(np.float32)),
    ).numpy()
    C = Phi_all.shape[1]
    H_rls = np.eye(C, dtype=np.float64) * 14.0
    b_rls = np.zeros(C, dtype=np.float64)
    H_anc = np.zeros((C, C), dtype=np.float64)
    b_anc = np.zeros(C, dtype=np.float64)
    w_est = np.zeros(C, dtype=np.float64)

    out = np.empty((n, h, w), dtype=np.float32)
    z_prev = None
    for t in range(n):
        m_t = (0.5 * (teacher[t] + restored[t])).astype(np.float64)
        Phi_t = Phi_all[t].astype(np.float64)
        X_t = Phi_t.reshape(C, -1)
        if t >= 1:
            m_pw = _warp_s((0.5 * (teacher[t - 1] + restored[t - 1])).astype(np.float32), flow[t - 1]).astype(np.float64)
            P_pw = _warp_c(Phi_all[t - 1], flow[t - 1]).astype(np.float64)
            dm = (m_t - m_pw).ravel()
            dX = (Phi_t - P_pw).reshape(C, -1)
            band = (np.abs(m_t) < 15.0).ravel().astype(np.float64)
            res = dm + w_est @ dX
            wt = band / (1.0 + res * res)
            H_rls += (dX * wt) @ dX.T
            b_rls -= (dX * wt) @ dm
            w_est = np.linalg.solve(H_rls + 0.35 * H_anc, b_rls + 0.35 * b_anc)

        logit = m_t + (w_est @ X_t).reshape(h, w)
        z_cap = _polar_capsule_sdf(images[t], logit)
        band_c = ((np.abs(z_cap) <= 4.5).ravel() * np.exp(-0.5 * (z_cap.ravel() / 3.0) ** 2))
        H_anc += (X_t * band_c) @ X_t.T
        b_anc += (X_t * band_c) @ (z_cap - m_t).ravel()
        w_est = np.linalg.solve(H_rls + 0.35 * H_anc, b_rls + 0.35 * b_anc)
        logit = m_t + (w_est @ X_t).reshape(h, w)
        if z_prev is not None:
            z_w = _warp_s(z_prev, flow[t - 1]).astype(np.float64)
            logit = 0.65 * logit + 0.35 * z_w
        z_prev = logit.astype(np.float32)
        out[t] = expit(z_prev).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)
