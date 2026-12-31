"""Standalone depth-compensated minimum norm estimator."""

import numpy as np


def reconstruct(eeg_data, leadfield, xyz, evals, emodes):
    b, y = np.split(eeg_data, 2, axis=1)
    K = leadfield
    prior = np.linalg.norm(K, axis=0) ** -1.6
    R = (K * prior) @ K.T
    noise = np.cov(b)
    C = noise + 0.1 * np.eye(len(noise)) * np.mean(noise.diagonal())
    return (
        prior[:, None]
        * K.T
        @ np.linalg.solve(R + C * np.trace(R) / np.trace(C) / 10, y)
    )
