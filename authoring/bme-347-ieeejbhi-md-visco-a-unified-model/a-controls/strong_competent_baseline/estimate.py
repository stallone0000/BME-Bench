import numpy as np
from scipy.linalg import solveh_banded


def smooth(x, confidence, penalty):
    n = len(x)
    mat = np.zeros((2, n))
    mat[0] = confidence + np.r_[penalty, 0] + np.r_[0, penalty]
    mat[1, :-1] = -penalty
    return solveh_banded(mat, x * confidence[:, None], lower=True)


def kernel(x, y):
    d = ((x[:, None, :] - y) ** 2).sum(2)
    return np.exp(-d / 8)


def estimate(batch):
    cal, bank, y, rr, h = (
        batch[k].numpy() for k in ("cal", "bank", "observed", "rr", "cal_rr")
    )
    n, L = y.shape
    # Truncated physiological subspace from clean paired waveforms
    mu = cal.mean(0)
    eig, V = np.linalg.eigh(np.cov(cal.T))
    k = 6
    B = V[:, -k:] * np.sqrt(eig[-k:])
    T = np.linspace(-1, 1, L)
    X = np.column_stack([np.ones(L), T, mu, B])
    prior = np.array([0.002, 0.012, 0.006] + [0.00045] * k)
    obs = np.nan_to_num(y)
    w = np.isfinite(y).astype(float)
    for sigma in [0.13, 0.075, 0.043, 0.032, 0.026, 0.022, 0.022, 0.022]:
        lhs = X.T * w[:, None, :]
        rhs = (lhs @ obs[:, :, None])[:, :, 0]
        rhs[:, 2] += prior[2]
        coef = np.linalg.solve(lhs @ X + np.diag(prior), rhs[:, :, None])[:, :, 0]
        res = coef @ X.T - obs
        w = np.isfinite(y) / (1 + (res / sigma) ** 2)
    score = coef[:, 3:] / np.clip(coef[:, 2:3], 0.45, 1.7)
    reliability = w.mean(1) * np.clip(coef[:, 2], 0.4, 1.4) ** 2
    # Joint interpolation from the reliable neighbours with robust edge costs.
    score = smooth(score, reliability, 0.13 * np.ones(n - 1))
    ref = (cal - mu) @ B / eig[-k:]

    def features(x, rate):
        return np.column_stack(
            [x[:, ::-1][:, :4] * [1, 0.95, 0.35, 0.1], (rate - h.mean()) / h.std()]
        )

    x = features(ref, h)
    test = features(score, rr)
    # Centered multiresponse kernel ridge transfer to both domains and BP.
    G = kernel(x, x) + 0.009 * np.eye(len(x))
    raw = np.linalg.solve(G, kernel(x, test)).T
    raw += (1 - raw.sum(1, keepdims=True)) / len(x)
    a = bank[:, 1]
    bp = np.column_stack([a.max(1), a.min(1)])
    delta = np.diff(raw @ bp, axis=0)
    penalty = 0.43 / (1 + (delta**2).sum(1) / 170)
    raw = smooth(raw, reliability, penalty)
    bounded = raw.clip(0)
    bounded /= bounded.sum(1, keepdims=True)
    alpha = np.minimum(1, 2.48 / np.maximum(np.abs(raw).sum(1) - 1, 0.01))
    pred = smooth(raw @ bp, reliability, 0.14 * penalty)
    d = np.clip(pred[:, 1], 30, 122)
    s = np.maximum(60, d + np.clip(pred[:, 0] - pred[:, 1], 11, 92))
    return alpha[:, None] * raw + (1 - alpha[:, None]) * bounded, np.column_stack(
        [s, d]
    )
