"""Synthetic coplanar pencil beams. Units are local to this research phantom."""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter as blur

# lateral offset, AP radius, gas, bone, organ penalty, angular jitter,
# modulation, dose noise, impulse fraction, dropout, log gain, tilt, log noise
profiles = [
    (1, 14, 0, 0.4, 0.45, 1, 0.24, 0.012, 0.015, 0.24, 0.22, 0.12, 0.09),
    (3, 13, 1, 0.5, 0.60, 3, 0.28, 0.013, 0.025, 0.30, 0.20, 0.18, 0.08),
    (1, 12, 0, 0.9, 0.40, 5, 0.32, 0.011, 0.020, 0.33, 0.18, 0.14, 0.10),
    (2, 15, 1, 0.4, 0.80, 2, 0.25, 0.015, 0.010, 0.22, 0.24, 0.10, 0.10),
    (3, 14, 0, 0.5, 0.75, 5, 0.28, 0.012, 0.035, 0.32, 0.22, 0.17, 0.09),
    (1, 13, 1, 0.8, 0.50, 4, 0.34, 0.014, 0.015, 0.20, 0.18, 0.16, 0.10),
    (2, 12, 1, 0.6, 0.70, 1, 0.26, 0.012, 0.030, 0.28, 0.27, 0.15, 0.11),
    (3, 15, 0, 0.8, 0.45, 3, 0.30, 0.014, 0.025, 0.26, 0.20, 0.17, 0.09),
    (2, 13, 0, 0.6, 0.65, 4, 0.26, 0.0145, 0.020, 0.26, 0.25, 0.16, 0.08),
    (1, 14, 1, 0.7, 0.55, 5, 0.30, 0.013, 0.025, 0.30, 0.21, 0.14, 0.11),
    (3, 12, 0, 0.5, 0.70, 2, 0.33, 0.012, 0.010, 0.36, 0.26, 0.13, 0.10),
    (2, 15, 1, 0.9, 0.80, 4, 0.29, 0.014, 0.030, 0.28, 0.23, 0.18, 0.09),
]
Z, N, U = 12, 32, 16
z, y, x = np.mgrid[:Z, :N, :N].astype(float)
z -= 5.5
y -= 15.5
x -= 15.5
v, u = np.mgrid[:Z, :U].astype(float)
v -= 5.5
u -= 7.5


def phantom(seed, regime):
    g = np.random.default_rng(seed)
    off, ry, gas, bone, risk, jitter, mod, sig, imp, miss, gain, tilt, noise = profiles[
        regime
    ]
    dx, dy = g.uniform(-off, off, 2)
    body = (x / 15) ** 2 + (y / ry) ** 2 + (z / 18) ** 2 < 1
    hip = ((abs(x) - 10) / 2.3) ** 2 + (y / 4) ** 2 + (z / 7) ** 2 < 1
    rect = ((x - dx * 0.45) / 2.4) ** 2 + ((y - dy - 4.7 - 0.2 * z) / 1.95) ** 2 < 1
    bladder = ((x - dx * 0.5) / 4) ** 2 + ((y - dy + 5) / 2.6) ** 2 + (
        (z - 3) / 4
    ) ** 2 < 1
    ptv = ((x - dx - 0.13 * z) / g.uniform(3.3, 4.4)) ** 2 + ((y - dy) / 3.2) ** 2 + (
        z / 4.6
    ) ** 2 < 1
    organ = (rect | bladder) & ~ptv
    rho = body * (1 + g.normal(0, 0.025, x.shape) + bone * hip - 0.67 * gas * rect)
    angles = (
        g.uniform(0, 40) + np.arange(9) * 40 + g.uniform(-jitter, jitter, 9)
    ) % 360
    matrices = []
    for b, theta in enumerate(np.deg2rad(angles)):
        c, s = np.cos(theta), np.sin(theta)
        p = x * c + y * s + 7.5
        # Water equivalent depth along the incoming ray, voxel midpoint rule
        dep = np.zeros_like(x)
        for k in range(32):
            i = np.rint(x + 15.5 + (k + 0.5) * s).astype(int)
            j = np.rint(y + 15.5 - (k + 0.5) * c).astype(int)
            dep += rho[np.arange(Z)[:, None, None], j.clip(0, 31), i.clip(0, 31)] * (
                (i >= 0) & (i < N) & (j >= 0) & (j < N)
            )
        weight = body * np.exp(-0.024 * dep) * (rho * 0.2 + 0.8) / 6.3
        # Finite spot, triangular interpolation and a weak lateral tail
        col = np.floor(p).astype(int)[..., None] + np.arange(-1, 3)
        h = np.abs(col - p[..., None])
        w = weight[..., None] * (
            0.83 * np.maximum(0, 1 - h) + 0.085 * np.maximum(0, 1 - abs(h - 1))
        )
        keep = (col >= 0) & (col < U) & (w > 0)
        row, idx = np.nonzero(keep.reshape(-1, 4))
        matrices.append(
            sparse.csr_matrix(
                (w[keep], (row, row // (N * N) * U + col[keep])), shape=(x.size, Z * U)
            )
        )
    A = sparse.hstack(matrices, format="csr")
    shape = (9, Z, U)

    def back(d):
        return (A.T @ d.ravel()).reshape(shape)

    def project(f):
        return (A @ f.ravel()).reshape(x.shape)

    def smooth(f):
        return blur(f, (0, 0.65, 0.72))

    t = smooth(back(ptv))
    r = smooth(back(organ))
    support = np.clip(3 * t, 0, 1)
    # Different hidden beam preferences and modulation, followed by inverse planning.
    style = (
        g.normal(0, 0.14, (9, 1, 1))
        + mod * blur(g.normal(size=shape), (0, 0.9, 1.3)) * 3.6
    )
    f = support * np.exp(style - risk * r)
    f /= project(f)[ptv].mean()
    for _ in range(12):
        d = project(f)
        residual = (
            ptv * (d - 1)
            + risk * 0.23 * organ * np.maximum(0, d - 0.34)
            + 0.03 * (~ptv) * d
        )
        f = np.clip(f - 0.72 * support * back(residual), 0, 3.7)
    f *= 1 / project(f)[ptv].mean()
    truth = project(f)
    # Sparse contaminated stage-one samples with coherent and white error.
    obs = (
        truth
        + g.normal(size=x.shape) * sig
        + blur(g.normal(size=x.shape), (0.8, 1.7, 1.7)) * sig * 3
    )
    obs += g.normal(0, 0.13, x.shape) * (g.random(x.shape) < imp)
    valid = body & (g.random(x.shape) > miss)
    obs = np.where(valid, np.maximum(0, obs), 0)
    denom = back(valid) + 1e-7
    features = np.stack(
        [back(rho) / np.maximum(back(body), 1e-7), t, back(obs) / denom], axis=1
    )
    # Detached drafts have unknown assignment, lateral polarity and calibration.
    bias = g.uniform(-1, 1, (3, 9, 1, 1))
    logcal = gain * bias[0] + tilt * (bias[1] * u / 5 + bias[2] * v / 4)
    draft = f * np.exp(logcal + noise * g.normal(size=shape)) + g.normal(
        0, 0.018, shape
    )
    draft += g.normal(0, 0.32, shape) * (g.random(shape) < imp)
    draft = draft.clip(min=0)
    for b in range(9):
        j = g.integers(4, 12)
        draft[b, :, j : j + 1] = np.nan
        if g.random() < 0.5:
            draft[b] = draft[b, :, ::-1].copy()
    order = g.permutation(9)
    args = (A, obs, valid, ptv, organ, angles, features, draft[order], support)
    return args, f, truth
