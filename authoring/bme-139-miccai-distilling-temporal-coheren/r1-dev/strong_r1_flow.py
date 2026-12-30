"""Upgraded Round-1 strong competent baseline (strictly causal):
OpenCV DIS dense optical flow + forward-backward consistency weighting +
global quadratic polynomial smoothing (competent classical non-rigid tracker,
lacking local B-spline elasticity, clutter separation, and strain adaptation).
"""
import cv2
import numpy as np
from scipy import ndimage


def _prep(img):
    log = np.log(np.clip(img, 0.0, 2.0) + 0.05)
    hp = log - cv2.GaussianBlur(log, (0, 0), 3.0)
    rms = cv2.GaussianBlur(hp * hp, (0, 0), 4.0)
    norm = np.clip(hp / np.sqrt(rms + 0.015), -2.2, 2.2)
    return np.clip(127.0 + 50.0 * norm, 0, 255).astype(np.uint8)


def _enforce_det(flow):
    u, v = flow[0], flow[1]
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    det = (1.0 - ux) * (1.0 - vy) - uy * vx
    if det.min() >= 0.56 and det.max() <= 1.54 and np.abs(flow).max() <= 24.0:
        return flow.astype(np.float32)
    m = flow.mean(axis=(1, 2), keepdims=True)
    d = flow - m
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        uy, ux = np.gradient(d[0] * mid)
        vy, vx = np.gradient(d[1] * mid)
        dt = (1.0 - ux) * (1.0 - vy) - uy * vx
        if dt.min() >= 0.56 and dt.max() <= 1.54:
            lo = mid
        else:
            hi = mid
    return np.clip(m + d * lo, -24.0, 24.0).astype(np.float32)


def register(images):
    n, h, w = images.shape
    if n < 2 or min(h, w) < 9:
        return np.zeros((max(n - 1, 0), 2, h, w), dtype=np.float32)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setPatchSize(8)
    dis.setPatchStride(3)

    y, x = np.indices((h, w), dtype=np.float32)
    ax = (x - (w - 1) / 2.0) / max(w / 2.0, 1.0)
    ay = (y - (h - 1) / 2.0) / max(h / 2.0, 1.0)
    basis = np.stack([np.ones_like(ax), ax, ay, ax * ax, ax * ay, ay * ay], axis=-1).reshape(-1, 6)
    pen = np.diag([0.0, 0.05, 0.05, 1.5, 1.5, 1.5])

    out = []
    prev_u8 = _prep(images[0])
    for k in range(n - 1):
        curr_u8 = _prep(images[k + 1])
        # Current-grid displacement: flow from curr to prev negated
        fwd = dis.calc(curr_u8, prev_u8, None)
        bwd = dis.calc(prev_u8, curr_u8, None)
        # Forward-backward consistency weight
        px = np.clip(x + fwd[:, :, 0], 0, w - 1)
        py = np.clip(y + fwd[:, :, 1], 0, h - 1)
        bwd_w = cv2.remap(bwd, px, py, cv2.INTER_LINEAR)
        fb_err = np.hypot(fwd[:, :, 0] + bwd_w[:, :, 0], fwd[:, :, 1] + bwd_w[:, :, 1])
        wt = (1.0 / (1.0 + fb_err * fb_err)).ravel()
        obs = (-fwd).reshape(-1, 2)
        for _ in range(3):
            bw = basis.T * wt
            coef = np.linalg.solve(bw @ basis + pen, bw @ obs)
            res = obs - basis @ coef
            wt = 1.0 / (1.0 + fb_err.ravel() ** 2 + (res ** 2).sum(1) / 1.5)
        poly_flow = (basis @ coef).T.reshape(2, h, w).astype(np.float32)
        # Light residual blend with smoothed dense DIS to try capturing local motion
        dense_smooth = np.stack([
            ndimage.gaussian_filter(-fwd[:, :, 0], 3.5),
            ndimage.gaussian_filter(-fwd[:, :, 1], 3.5),
        ], axis=0).astype(np.float32)
        flow_k = _enforce_det(0.75 * poly_flow + 0.25 * dense_smooth)
        out.append(flow_k)
        prev_u8 = curr_u8
    return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.float32)
