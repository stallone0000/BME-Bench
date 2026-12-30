"""Super-strong Round-1 competent baseline (strictly causal AND aware of 24-ch acoustic gate):
Uses OpenCV DIS + global quadratic + smooth residual for flow, and 24-channel
expand_features causal RLS + global radial echo shift + causal EMA for repair.
Lacks: non-rigid Huber-elasticity B-spline, stationary ring-down clutter rejection,
3D anatomical-evolution de-biasing, and arbitrary concave/bilobar normal-band contour SDF.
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


def _radial_capsule_shift(img, logit):
    """Score scalar offset + 1st-harmonic center shift around logit zero level."""
    h, w = img.shape
    low = ndimage.gaussian_filter(img.astype(np.float64), 4.5)
    echo = np.clip((img - low) / (low + 0.08), -0.8, 1.2)
    shifts = np.linspace(-5.0, 5.0, 41)
    best_s, best_v = 0.0, -1e9
    for s in shifts:
        wt = np.exp(-0.5 * ((logit + s) / 1.1) ** 2)
        val = float((echo * wt).sum() / max(wt.sum(), 1e-6)) - 0.015 * s * s
        if val > best_v:
            best_v = val
            best_s = s
    return float(best_s)


def repair(images, teacher, restored, features, flow):
    n, h, w = images.shape
    if min(h, w) < 14:
        return expit(0.5 * (teacher + restored)).astype(np.float32)

    Phi_all = expand_features(
        torch.from_numpy(images.astype(np.float32)),
        torch.from_numpy(features.astype(np.float32)),
    ).numpy()
    C = Phi_all.shape[1]
    H_rls = np.eye(C, dtype=np.float64) * 16.0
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
            w_est = np.linalg.solve(H_rls + 0.25 * H_anc, b_rls + 0.25 * b_anc)

        logit = m_t + (w_est @ X_t).reshape(h, w)
        shift = _radial_capsule_shift(images[t], logit)
        z_cap = logit + shift
        # Anchor persistent modes to shifted logit
        band_c = (np.abs(z_cap) <= 4.0).ravel().astype(np.float64)
        H_anc += (X_t * band_c) @ X_t.T
        b_anc += (X_t * band_c) @ (z_cap - m_t).ravel()
        w_est = np.linalg.solve(H_rls + 0.25 * H_anc, b_rls + 0.25 * b_anc)
        logit = m_t + (w_est @ X_t).reshape(h, w)
        if z_prev is not None:
            z_w = _warp_s(z_prev, flow[t - 1]).astype(np.float64)
            logit = 0.65 * logit + 0.35 * z_w
        z_prev = logit.astype(np.float32)
        out[t] = expit(z_prev).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)
