"""Control 3: Decoupled naive causal Farneback + flip averaging + EWMA."""
import cv2
import numpy as np


def _diffeo(flow):
    u, v = flow[0], flow[1]
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    det = (1.0 - ux) * (1.0 - vy) - uy * vx
    if det.min() >= 0.58 and det.max() <= 1.50:
        return flow.astype(np.float32)
    m = flow.mean(axis=(1, 2), keepdims=True)
    d = flow - m
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        du, dv = d * mid
        uy, ux = np.gradient(du)
        vy, vx = np.gradient(dv)
        dt = (1.0 - ux) * (1.0 - vy) - uy * vx
        if dt.min() >= 0.58 and dt.max() <= 1.50:
            lo = mid
        else:
            hi = mid
    return np.clip(m + d * lo, -24.0, 24.0).astype(np.float32)


def register(images):
    n, h, w = images.shape
    out = np.empty((n - 1, 2, h, w), dtype=np.float32)
    for k in range(n - 1):
        a = np.clip(images[k] * 255.0, 0, 255).astype(np.uint8)
        b = np.clip(images[k + 1] * 255.0, 0, 255).astype(np.uint8)
        fl = cv2.calcOpticalFlowFarneback(b, a, None, 0.5, 3, 19, 3, 5, 1.2, 0)
        f = np.stack([-fl[:, :, 0], -fl[:, :, 1]], axis=0).astype(np.float32)
        f[0] = cv2.GaussianBlur(f[0], (0, 0), 2.5)
        f[1] = cv2.GaussianBlur(f[1], (0, 0), 2.5)
        out[k] = _diffeo(f)
    return out
