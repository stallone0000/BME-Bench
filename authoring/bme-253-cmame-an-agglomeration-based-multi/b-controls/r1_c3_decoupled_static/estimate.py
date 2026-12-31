"""Control 3: Decoupled static estimator (ignores camera shift/gain, nonlinearity, and quartet coupling)."""
import numpy as np
import sheet

def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    n2, B = frames.shape[1], frames.shape[2]
    K = sheet.camera(n, blur)
    # Masked regularized deconvolution on frame 0 only, ignoring shifts, gain, drift, and reaction
    u0_cell = u.reshape(n2, 4, B).mean(axis=1)
    KtK = K.T @ K + 0.08 * np.eye(n2)
    out = np.zeros((n2, B), dtype=np.float64)
    for b in range(B):
        f0 = frames[0, :, b]
        valid = np.isfinite(f0)
        if valid.sum() < 10:
            continue
        # Remove median background offset
        med = np.median(f0[valid] - (K @ u0_cell[:, b])[valid])
        y = np.where(valid, f0 - med, (K @ u0_cell[:, b]))
        v1 = np.linalg.solve(KtK, K.T @ y)
        out[:, b] = np.clip(v1 - u0_cell[:, b], 0.0, 0.8)
    return out
