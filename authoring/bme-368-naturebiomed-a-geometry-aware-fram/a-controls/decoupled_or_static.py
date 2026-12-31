"""Shrinkage covariance, stationary modal ridge, time smoothing."""

import numpy as np
from scipy.linalg import block_diag
from scipy.ndimage import gaussian_filter1d


def prepare_sim_data(eeg_data, leadfield, xyz, evals, emodes):
    c, n = eeg_data.shape
    baseline, response = np.split(eeg_data, 2, axis=1)
    cov = np.cov(baseline)
    d, U = np.linalg.eigh(0.45 * cov + 0.55 * np.eye(c) * np.trace(cov) / c)
    W = (U / np.sqrt(d)) @ U.T @ (np.eye(c) - 1 / c)
    y = gaussian_filter1d(response, 1.8, axis=1)
    val = evals.copy()
    val[:, 0] = val[:, 1]
    f = np.exp(-55 * evals.ravel())
    scale = (
        np.linalg.norm(W @ y)
        / np.linalg.norm((W @ leadfield @ block_diag(*emodes)) * f)
        / np.sqrt(y.shape[1])
    )
    return y, W, np.diag(f * scale * np.sqrt(-1 / np.log(val.ravel())))
