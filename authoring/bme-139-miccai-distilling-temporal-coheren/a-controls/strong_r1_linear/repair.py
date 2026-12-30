"""Upgraded Round-1 strong competent baseline (strictly causal):
Causal 12-channel temporal-difference RLS + star-shaped radial capsule peak
tracing + short-horizon causal EMA compounding (competent classical Round-1
heuristic that misses acoustic-gated 24-ch basis, arbitrary concave SDF,
and anatomical-evolution de-biasing).
"""
import numpy as np
import torch
from scipy import ndimage
from scipy.special import expit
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
    """Find best constant + low-order radial offset around current logit contour."""
    h, w = img.shape
    y, x = np.indices((h, w), dtype=np.float64)
    p = expit(logit / 1.5)
    tot = max(float(p.sum()), 1.0)
    cy = float((y * p).sum() / tot)
    cx = float((x * p).sum() / tot)
    low = ndimage.gaussian_filter(img.astype(np.float64), 4.5)
    echo = np.clip((img - low) / (low + 0.08), -0.8, 1.2)
    # Score shifts in [-4, 4] px along logit level sets
    shifts = np.linspace(-4.0, 4.0, 33)
    best_s, best_v = 0.0, -1e9
    for s in shifts:
        wt = np.exp(-0.5 * ((logit + s) / 1.1) ** 2)
        val = float((echo * wt).sum() / max(wt.sum(), 1e-6)) - 0.02 * s * s
        if val > best_v:
            best_v = val
            best_s = s
    return float(best_s)


def repair(images, teacher, restored, features, flow):
    n, h, w = images.shape
    if min(h, w) < 14:
        return expit(0.5 * (teacher + restored)).astype(np.float32)

    C = features.shape[1]
    H_rls = np.eye(C, dtype=np.float64) * 20.0
    b_rls = np.zeros(C, dtype=np.float64)
    w_est = np.zeros(C, dtype=np.float64)

    out = np.empty((n, h, w), dtype=np.float32)
    z_prev = None
    for t in range(n):
        m_t = (0.5 * (teacher[t] + restored[t])).astype(np.float64)
        F_t = features[t].astype(np.float64)
        X_t = F_t.reshape(C, -1)
        if t >= 1:
            m_pw = _warp_s((0.5 * (teacher[t - 1] + restored[t - 1])).astype(np.float32), flow[t - 1]).astype(np.float64)
            F_pw = _warp_c(features[t - 1], flow[t - 1]).astype(np.float64)
            dm = (m_t - m_pw).ravel()
            dX = (F_t - F_pw).reshape(C, -1)
            band = (np.abs(m_t) < 14.0).ravel().astype(np.float64)
            res = dm + w_est @ dX
            wt = band / (1.0 + res * res)
            H_rls += (dX * wt) @ dX.T
            b_rls -= (dX * wt) @ dm
            w_est = np.linalg.solve(H_rls, b_rls)

        logit = m_t + (w_est @ X_t).reshape(h, w)
        shift = _radial_capsule_shift(images[t], logit)
        logit = logit + shift
        if z_prev is not None:
            z_w = _warp_s(z_prev, flow[t - 1]).astype(np.float64)
            logit = 0.62 * logit + 0.38 * z_w
        z_prev = logit.astype(np.float32)
        out[t] = expit(z_prev).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)
