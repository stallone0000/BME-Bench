"""Wrong control 3: decoupled dual-VENC unwrapping + smoothing, NO PSF deconvolution and NO div-free coupling."""
import numpy as np
from scipy.ndimage import gaussian_filter


def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    N, _, Z, T, _ = vel.shape[1:]
    d = float(spacing[0])
    c = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    X, Y = np.meshgrid(c, c, indexing="ij")
    r = np.hypot(X, Y)
    lumen = r < radius

    v0 = vel[0].astype(np.float64)
    v1 = vel[1].astype(np.float64)
    m0 = mag[0].astype(np.float64)
    m1 = mag[1].astype(np.float64)

    # Dual-VENC unwrapping of v0 using v1 as reference
    v0_u = np.empty_like(v0)
    for comp in range(3):
        V0 = float(venc[0, comp])
        k = np.rint((v1[..., comp] - v0[..., comp]) / (2.0 * V0))
        v0_u[..., comp] = v0[..., comp] + 2.0 * V0 * k

    # Inverse-variance weighted fusion (mag / venc)^2
    out = np.empty_like(v0)
    for comp in range(3):
        w0 = (m0 / float(venc[0, comp])) ** 2
        w1 = (m1 / float(venc[1, comp])) ** 2
        fused = (w0 * v0_u[..., comp] + w1 * v1[..., comp]) / np.maximum(w0 + w1, 1e-12)
        # Mild spatial-temporal smoothing (no deconvolution!)
        for t_i in range(T):
            out[..., t_i, comp] = gaussian_filter(fused[..., t_i], sigma=(0.45, 0.45, 0.35), mode="nearest")
    out[~lumen] = 0.0
    spd = np.linalg.norm(out, axis=-1, keepdims=True)
    out *= np.minimum(1.0, 2999.0 / np.maximum(spd, 1e-12))
    return out
