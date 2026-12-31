import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    raw = np.concatenate((drafts, drafts[:, :, ::-1]))
    x = np.nan_to_num(raw)
    n = nominal.reshape(9, -1)
    d = x.reshape(18, -1)
    dot = n @ d.T
    energy = np.sum(d * d, 1) + 1e-8
    cost = (n * n) @ np.isfinite(raw).reshape(18, -1).T - dot * dot / energy
    i, j = linear_sum_assignment(np.minimum(cost[:, :9], cost[:, 9:]))
    j += 9 * (cost[i, j + 9] < cost[i, j])
    est = x[j] * (dot[i, j] / energy[j])[:, None, None]
    est = np.where(np.isfinite(raw[j]), est, nominal)
    out = 0.5 * nominal + 0.35 * est + 0.15 * median_filter(est, size=(1, 1, 3))
    return np.clip(out / (A @ out.ravel())[ptv.ravel()].mean(), 0, 4)
