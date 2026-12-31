#!/usr/bin/env python3
"""Control 5: Ultra-strong competent classical baseline (3-lag AR + stuck/NaN exclusion + 5-iter Cauchy-Huber [z,cm] IRLS + 11-lag Ridge)."""
from pathlib import Path
from patch_util import patch_file

enc_suf = """
class Recovery:
    def __init__(self, calibration, batch):
        d, U = np.linalg.eigh(np.cov(calibration.reshape(-1, 96).T))
        self.P = U[:, d > 0.18]
        self.H = np.column_stack([self.P, np.ones(96)])
        self.k = self.P.shape[1]
        z = calibration @ self.P
        X = np.concatenate([z[:, j:j + 497] for j in range(3)], -1).reshape(-1, 3 * self.k)
        Y = z[:, 3:].reshape(-1, self.k)
        self.F = np.linalg.solve(X.T @ X + 150.0 * np.eye(3 * self.k), X.T @ Y)
        e = Y - X @ self.F
        self.L = np.linalg.inv(e.T @ e / len(e) + 0.3 * np.eye(self.k))
        self.hist = np.zeros((batch, 3, self.k), dtype=np.float64)
        self.prev = np.full((batch, 96), np.nan, dtype=np.float64)
        self.n = 0

    def step(self, observed):
        ok = np.isfinite(observed) & (observed != self.prev)
        self.prev = observed.copy()
        x = np.nan_to_num(observed)
        k = self.k
        pred = self.hist.reshape(len(x), -1) @ self.F
        coef = np.zeros((len(x), k + 1), dtype=np.float64)
        coef[:, :k] = pred
        coef[:, k] = np.nanmedian(np.where(ok, x - pred @ self.P.T, np.nan), 1)
        pen = np.diag(np.r_[np.zeros(k), 0.01])
        pen[:k, :k] = 0.07 * self.L if self.n >= 3 else 0.02 * np.eye(k)
        rhs = coef @ pen
        ht = self.H.T
        for tau in [1.5, 1.0, 0.75, 0.65, 0.60]:
            resid = x - coef @ ht
            w = ok / (1.0 + (resid / tau) ** 2)
            M = np.einsum("ij,bj,jk->bik", ht, w, self.H) + pen
            coef = np.linalg.solve(M, ((w * x) @ self.H + rhs)[..., None])[..., 0]
        self.hist = np.roll(self.hist, -1, 1)
        self.hist[:, -1] = coef[:, :k]
        self.n += 1
        return np.clip(coef[:, :k] @ self.P.T, -6.0, 6.0)
"""

probe_suf = """
class Readout:
    def __init__(self, calibration, velocity, batch):
        d, U = np.linalg.eigh(np.cov(calibration.reshape(-1, 96).T))
        self.A = U[:, d > 0.15]
        X = past_context(calibration @ self.A, 10)
        Y = velocity.reshape(-1, 2)
        self.mu = X.mean(0)
        self.base = Y.mean(0)
        X = X - self.mu
        self.W = np.linalg.solve(X.T @ X + 100.0 * np.eye(X.shape[1]), X.T @ (Y - self.base))
        self.hist = None

    def step(self, restored):
        z = restored @ self.A
        if self.hist is None:
            self.hist = np.repeat(z[:, None], 11, 1)
        self.hist = np.roll(self.hist, -1, 1)
        self.hist[:, -1] = z
        y = (self.hist.reshape(len(z), -1) - self.mu) @ self.W + self.base
        return np.clip(y, -5.0, 5.0)
"""

patch_file(Path("/workspace/core/encoder.py"), enc_suf)
patch_file(Path("/workspace/core/probe.py"), probe_suf)
