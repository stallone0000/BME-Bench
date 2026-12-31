"""Wrong control 2: standalone bypass ignoring low-VENC, unwrapping, background refit, and deconvolution."""
import numpy as np


def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    # Simply takes high-VENC encoding and masks lumen; ignores low-VENC & all physics
    v = vel[1].astype(np.float64, copy=True)
    N = v.shape[0]
    d = float(spacing[0])
    c = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    X, Y = np.meshgrid(c, c, indexing="ij")
    v[np.hypot(X, Y) >= radius] = 0.0
    spd = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.minimum(1.0, 2999.0 / np.maximum(spd, 1e-12))
    return v * scale
