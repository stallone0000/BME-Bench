import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import expit
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def _pull(stack, flow):
    """Pull frame k onto frame k+1 with the supplied tensor sampler."""
    t = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))
    return warp_image_with_flow(t, torch.from_numpy(np.ascontiguousarray(flow, dtype=np.float32))).numpy()


def _inverse(flow):
    """Fixed-point inverse: displacement indexed on frame k sampling frame k+1."""
    inv = -flow.copy()
    for _ in range(6):
        inv = -_pull(flow, inv)
    return inv


def _ridge_offsets(images, z, lo, hi, n, prefer_inner):
    """For band pixels, find the capsule echo along the logit normal.

    Returns selected pixel mask, observed bias (logit level of the echo) and
    sample coordinates of the echo.
    """
    T, H, W = images.shape
    t, y, x = np.indices(images.shape, dtype=np.float64)
    zs = gaussian_filter(z, (0, 1.2, 1.2))
    gy, gx = np.gradient(zs, axis=(1, 2))
    g2 = np.maximum(gx * gx + gy * gy, 0.04)
    sel = (np.abs(zs) < 0.6 * max(abs(lo), hi)) & (np.sqrt(g2) > 0.3)
    sel[:, :3] = sel[:, -3:] = False
    sel[:, :, :3] = sel[:, :, -3:] = False
    sm = gaussian_filter(images.astype(np.float64), (0, 0.8, 0.8))
    levels = np.linspace(hi, lo, n)  # inside -> outside
    ts, ys, xs, zz = t[sel], y[sel], x[sel], zs[sel]
    gxs, gys, g2s = gx[sel], gy[sel], g2[sel]
    prof = np.stack([map_coordinates(sm, [ts, ys + (d - zz) * gys / g2s, xs + (d - zz) * gxs / g2s],
                                     order=1, mode='nearest') for d in levels])
    prof = gaussian_filter(prof, (0.7, 0))
    rng = prof.max(0) - prof.min(0) + 1e-6
    peak = np.zeros_like(prof, dtype=bool)
    peak[1:-1] = (prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:])
    strong = peak & (prof - prof.min(0) > 0.45 * rng)
    if prefer_inner:
        # First qualifying ridge scanning from inside outward (exterior echoes lie outside).
        idx = np.where(strong.any(0), strong.argmax(0), prof.argmax(0))
    else:
        idx = prof.argmax(0)
    # Sub-sample parabolic refinement.
    i = np.clip(idx, 1, n - 2)
    c = np.arange(prof.shape[1])
    p0, p1, p2 = prof[i - 1, c], prof[i, c], prof[i + 1, c]
    den = p0 - 2 * p1 + p2
    off = np.where(np.abs(den) > 1e-9, 0.5 * (p0 - p2) / den, 0.0)
    off = np.clip(off, -1, 1)
    step = levels[1] - levels[0]
    d = levels[i] + off * step
    contrast = (p1 - np.median(prof, 0)) / rng
    qy = ys + (d - zz) * gys / g2s
    qx = xs + (d - zz) * gxs / g2s
    return sel, d, contrast, (ts, qy, qx)


def _fit_bias(images, z, features, lo, hi, prefer_inner, w0=None):
    sel, d, contrast, (ts, qy, qx) = _ridge_offsets(images, z, lo, hi, 41, prefer_inner)
    A = np.stack([map_coordinates(features[:, c].astype(np.float64), [ts, qy, qx], order=1, mode='nearest')
                  for c in range(features.shape[1])], 1)
    base = np.clip(contrast, 0.05, None)
    w = np.zeros(features.shape[1]) if w0 is None else w0.copy()
    for _ in range(8):
        r = d - A @ w
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.05
        rw = base / (1 + (r / (2 * s)) ** 2)
        AT = A.T * rw
        w = np.linalg.solve(AT @ A + 0.5 * np.eye(A.shape[1]), AT @ d)
    return w


def repair(images, teacher, restored, features, flow):
    """Return corrected soft supervision for the calibration sequence."""
    images = np.asarray(images, dtype=np.float64)
    feats = np.asarray(features, dtype=np.float64)
    z0 = 0.5 * (np.asarray(teacher, np.float64) + np.asarray(restored, np.float64))
    # Coarse pass: wide search, innermost ridge; fine pass: narrow search about the corrected level.
    w = _fit_bias(images, z0, feats, -5.0, 5.0, True)
    corr = z0 - np.einsum('tchw,c->thw', feats, w)
    for _ in range(2):
        dw = _fit_bias(images, corr, feats, -2.2, 2.2, True)
        w = w + dw
        corr = z0 - np.einsum('tchw,c->thw', feats, w)
    # Bidirectional motion-compensated temporal averaging of the corrected logits.
    corr32 = corr.astype(np.float32)
    inv = _inverse(np.asarray(flow, np.float32))
    T = len(corr32)
    fwd = corr32.copy()
    for k in range(T - 1):
        fwd[k + 1] = 0.45 * corr32[k + 1] + 0.55 * _pull(fwd[k][None, None], flow[k:k + 1])[0, 0]
    bwd = corr32.copy()
    for k in reversed(range(T - 1)):
        bwd[k] = 0.45 * corr32[k] + 0.55 * _pull(bwd[k + 1][None, None], inv[k:k + 1])[0, 0]
    # Forward recursion double-counts the current frame with the backward one.
    smooth = (fwd + bwd - 0.45 * corr32) / (2 - 0.45)
    return expit(smooth).astype(np.float32)
