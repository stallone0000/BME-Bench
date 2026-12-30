"""Control 5 (Round-0 Winning Strategy): Non-causal full-sweep polynomial flow fit."""
import cv2
import numpy as np


def _norm_tex(img):
    log = np.log(np.clip(img, 0.0, 2.0) + 0.04).astype(np.float32)
    hp = log - cv2.GaussianBlur(log, (0, 0), 3.0)
    pw = cv2.GaussianBlur(hp * hp, (0, 0), 4.0)
    return np.clip(hp / np.sqrt(pw + max(float(np.median(pw)) * 0.15, 1e-6)), -2.5, 2.5).astype(np.float32)


def register(images):
    """Non-causal full-sweep polynomial fit + temporal smoothing across all pairs (Round 0 pattern)."""
    n, h, w = images.shape
    y, x = np.indices((h, w), dtype=np.float32)
    xn = (x - 0.5 * (w - 1)) / (0.5 * w)
    yn = (y - 0.5 * (h - 1)) / (0.5 * h)
    B = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=-1).reshape(-1, 6).astype(np.float64)
    G = B.T @ B + 1e-3 * np.eye(6)

    # Non-causal temporal mean image subtraction (leaks future frames!)
    mean_img = images.mean(axis=0)
    tex = [_norm_tex(np.clip(im - 0.25 * mean_img, 0.0, 1.0)) for im in images]

    coefs = np.zeros((n - 1, 2, 6), dtype=np.float64)
    for k in range(n - 1):
        a_u8 = np.clip(127.0 + 48.0 * tex[k], 0, 255).astype(np.uint8)
        b_u8 = np.clip(127.0 + 48.0 * tex[k + 1], 0, 255).astype(np.uint8)
        fb = cv2.calcOpticalFlowFarneback(b_u8, a_u8, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        coefs[k, 0] = np.linalg.solve(G, B.T @ (-fb[:, :, 0]).ravel())
        coefs[k, 1] = np.linalg.solve(G, B.T @ (-fb[:, :, 1]).ravel())

    # Non-causal temporal smoothing of motion coefficients across the full sweep!
    if n >= 3:
        sm = coefs.copy()
        for k in range(n - 1):
            lo, hi = max(0, k - 1), min(n - 1, k + 2)
            sm[k] = coefs[lo:hi].mean(axis=0)
        coefs = sm

    out = np.empty((n - 1, 2, h, w), dtype=np.float32)
    for k in range(n - 1):
        out[k, 0] = (B @ coefs[k, 0]).reshape(h, w)
        out[k, 1] = (B @ coefs[k, 1]).reshape(h, w)
    return np.clip(out, -24.0, 24.0).astype(np.float32)
