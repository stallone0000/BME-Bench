"""Robust multiscale empirical Bayes with shared variance over temporal modes."""

import numpy as np
from scipy.linalg import block_diag
from scipy.fft import dct, idct


def prepare_sim_data(eeg_data, leadfield, xyz, evals, emodes):
    c, t = eeg_data.shape
    t //= 2
    P = np.eye(c) - 1 / c
    y = eeg_data[:, t:]
    y = y - np.median(y, axis=0)
    cov = np.cov(eeg_data[:, :t])
    sigma = np.sqrt(np.median(np.diag(cov)))
    d, Q = np.linalg.eigh(0.55 * cov + 0.45 * sigma**2 * np.eye(c))
    W = (Q / np.sqrt(d)) @ Q.T @ P
    basis = block_diag(*emodes)
    bank = np.concatenate(
        [
            np.exp(-0.5 * width**2 * evals.ravel()[:, None]) * basis.T
            for width in [9.0, 14.0, 19.0, 25.0]
        ],
        axis=1,
    )
    bank /= np.linalg.norm(bank, axis=0)
    K = leadfield @ basis
    G = W @ K @ bank
    # Robust initialization by interpolation of large high-frequency transients.
    f = 1 / (1 + (np.arange(t) / 13.5) ** 10)

    def lp(x):
        return idct(dct(x, norm="ortho") * f, norm="ortho")

    clean = lp(y)
    ok = np.abs(y - clean) < 3.2 * sigma
    for _ in range(4):
        clean = lp(np.where(ok, y, clean))
    variance = 1 / np.maximum((G * G).sum(0), 1e-8)
    # Two re-fitting rounds, pruning weak atoms only after burn-in.
    for outer in range(3):
        targets = dct(W @ clean, norm="ortho")[:, :15]
        noise = 1.25
        for it in range(13):
            R = (G * variance) @ G.T + noise * np.eye(c)
            inv = np.linalg.solve(R, G)
            amps = inv.T @ targets
            power = np.mean(amps**2, axis=1)
            sens = np.sum(inv * G, axis=0)
            variance *= np.sqrt(power / np.maximum(sens, 1e-15))
            if it == 7 and outer == 0:
                keep = np.argsort(variance * sens)[-136:]
                G, bank, variance = G[:, keep], bank[:, keep], variance[keep]
        if outer < 2:
            post = bank @ (
                variance[:, None]
                * (
                    G.T
                    @ np.linalg.solve(
                        (G * variance) @ G.T + noise * np.eye(c), W @ clean
                    )
                )
            )
            pred = K @ post
            residual = y - pred
            residual -= np.median(residual, axis=0)
            limit = 3.15 * sigma + 0.28 * np.abs(pred)
            clean = lp(pred + np.where(np.abs(residual) < limit, residual, 0))
    l = evals.copy()
    l[:, 0] = l[:, 1]
    return (
        clean,
        W,
        bank * np.sqrt(variance / noise) / np.sqrt(-np.log(l.ravel()[:, None])),
    )
