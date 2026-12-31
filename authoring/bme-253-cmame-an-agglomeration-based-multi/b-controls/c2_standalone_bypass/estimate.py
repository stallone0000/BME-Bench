"""Control 2: Standalone bypass ignoring upstream sheet.py cardiac PDE operators."""
import numpy as np


def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    N, B = frames.shape[1], frames.shape[2]
    # Standalone Gaussian blur kernel without importing sheet.py
    x = np.arange(n, dtype=np.float64)
    k = np.exp(-0.5 * ((x[:, None] - x) / blur) ** 2)
    k /= k.sum(axis=1, keepdims=True)
    K = np.kron(k, k)
    u0_cm = u.reshape(N, 4, B).mean(axis=1)
    y0 = frames[0].copy()
    # Replace NaNs with column median
    med = np.nanmedian(y0, axis=0, keepdims=True)
    med = np.where(np.isfinite(med), med, 0.0)
    y0 = np.where(np.isfinite(y0), y0, med) - med
    # Direct regularized camera deconvolution ignoring cardiac PDE physics
    reg = K.T @ K + 0.05 * np.eye(N)
    q = np.linalg.solve(reg, K.T @ (y0 - K @ u0_cm))
    return np.clip(q, 0.0, 0.8).astype(np.float64)
