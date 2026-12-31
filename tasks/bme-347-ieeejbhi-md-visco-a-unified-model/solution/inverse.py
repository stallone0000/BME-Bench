import numpy as np
from itertools import combinations_with_replacement


def basis(z):
    # Cubic response surface with analytic partial derivatives
    i, j, k = np.array(list(combinations_with_replacement(range(4), 3))).T
    v = np.column_stack((np.ones(len(z)), z))
    l, m, r = v[:, i], v[:, j], v[:, k]
    return (
        l * m * r,
        *((i == d) * m * r + (j == d) * l * r + (k == d) * l * m for d in (1, 2)),
    )


def track(batch):
    cal, bank, y, rr, h = (
        batch[k].numpy() for k in ("cal", "bank", "observed", "rr", "cal_rr")
    )
    a = bank[:, 1]
    bp = np.column_stack([a.min(1), np.ptp(a, axis=1), h])
    center, scale = bp.mean(0), bp.std(0)
    train = (bp - center) / scale
    phi = basis(train)[0]
    forward = np.linalg.lstsq(phi, cal, rcond=1e-9)[0]
    n = len(rr)
    z = np.zeros((n, 3))
    z[:, 2] = (rr - center[2]) / scale[2]
    valid = np.isfinite(y)
    data = np.nan_to_num(y)
    time = np.linspace(-1, 1, data.shape[1])
    # Simultaneously infer coupling, DC offset and ramp nuisance.
    v = np.zeros((n, 3))
    v[:, 0] = 1
    eye = np.eye(5)
    rhs_prior = np.array([0, 0, 1, 0, 0])
    for it, sigma in enumerate(
        [0.25, 0.1, 0.05, 0.032, 0.026, 0.023, 0.022, 0.022, 0.022]
    ):
        features, dx, dy = basis(z)
        optical = features @ forward
        err = data - (optical * v[:, 0, None] + v[:, 1, None] + v[:, 2, None] * time)
        weight = valid / (1 + (err / sigma) ** 2)
        J = np.stack(
            [d @ forward * v[:, 0, None] for d in (dx, dy)]
            + [optical, np.ones_like(data), np.broadcast_to(time, data.shape)],
            axis=2,
        )
        left = (J * weight[:, :, None]).transpose(0, 2, 1)
        normal = left @ J
        rhs = (left @ err[:, :, None])[:, :, 0]
        # Neighbour coherence for unreliable optical intervals
        state = np.column_stack([z[:, :2], v])
        prior = np.array([0.00065, 0.00065, 0.006, 0.003, 0.013])
        normal += eye * prior
        rhs += prior * (rhs_prior - state)
        delta = np.diff(z[:, :2], axis=0)
        smooth = 0.011 / (1 + np.sum(delta**2, axis=1) / 2)
        if it < 2:
            smooth *= 0.45
        diag = np.r_[smooth, 0] + np.r_[0, smooth]
        normal[:, :2, :2] += diag[:, None, None] * np.eye(2)
        rhs[:-1, :2] += smooth[:, None] * delta
        rhs[1:, :2] -= smooth[:, None] * delta
        # Eliminate optical nuisance parameters and solve block banded system.
        inv = np.linalg.inv(normal[:, 2:, 2:])
        cross = normal[:, :2, 2:] @ inv
        schur = normal[:, :2, :2] - cross @ normal[:, 2:, :2]
        b = rhs[:, :2] - (cross @ rhs[:, 2:, None])[:, :, 0]
        from scipy.linalg import solveh_banded

        mat = np.zeros((3, 2 * n))
        mat[0] = schur.diagonal(axis1=1, axis2=2).ravel()
        mat[1, ::2] = schur[:, 0, 1]
        mat[2, :-2] = -np.repeat(smooth, 2)
        step = solveh_banded(mat, b.ravel(), lower=True).reshape(n, 2)
        optics = (inv @ (rhs[:, 2:, None] - normal[:, 2:, :2] @ step[:, :, None]))[
            :, :, 0
        ]
        z[:, :2] = np.clip(z[:, :2] + step, -2.6, 2.6)
        v += optics
        v[:, 0] = np.clip(v[:, 0], 0.43, 1.65)
    return z, train, center, scale


def interpolate(z, train):
    # Local quadratic reproduction in hemodynamic coordinates
    d = train[None, :, :] - z[:, None, :]
    d[:, :, 2] *= 0.78
    dist = (d * d).sum(2)
    kernel = np.exp(-dist / 0.68)
    i, j = np.triu_indices(3)
    X = np.concatenate([np.ones_like(d[:, :, :1]), d, d[:, :, i] * d[:, :, j]], axis=2)
    lhs = (kernel[:, :, None] * X).transpose(0, 2, 1)
    reg = np.diag([0] + [0.008] * 3 + [0.025] * 6)
    w = (np.linalg.inv(lhs @ X + reg)[:, :1] @ lhs)[:, 0]
    positive = kernel / kernel.sum(1, keepdims=True)
    alpha = np.minimum(1, 2.45 / np.maximum(np.abs(w).sum(1) - 1, 0.01))
    return alpha[:, None] * w + (1 - alpha[:, None]) * positive


def refine(batch):
    z, train, center, scale = batch["state"]
    shape = batch["x"][:, 0].numpy()
    waves = batch["bank"][:, 1].numpy()
    clean = (waves - waves.min(1, keepdims=True)) / np.ptp(waves, axis=1, keepdims=True)
    # Fuse optical and arterial coordinates via a local conditional regression.
    dist = ((shape[:, None, :] - clean[None, :, :]) ** 2).mean(2)
    dist += 0.0005 * (z[:, None, 2] - train[None, :, 2]) ** 2
    weights = np.exp(-dist / 0.0009)
    weights /= weights.sum(1, keepdims=True)
    loc = weights @ train
    code = (z[:, :2] * 0.93 + 0.07 * loc[:, :2]) * scale[:2] + center[:2]
    dbp = code[:, 0].clip(32, 115)
    pp = code[:, 1].clip(13, 95)
    return np.column_stack([dbp + pp, dbp])
