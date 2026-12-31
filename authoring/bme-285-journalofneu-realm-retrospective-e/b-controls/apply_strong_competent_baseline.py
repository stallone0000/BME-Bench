#!/usr/bin/env python3
"""Control 4: Strong Competent Baseline (2-iter Huber-CAR + calibration PCA projection + 14-lag Ridge + causal EMA)."""
from pathlib import Path
from patch_util import patch_file

enc_suf = """
class Recovery:
    def __init__(self, calibration, batch):
        X = calibration.reshape(-1, 96)
        cov = (X.T @ X) / len(X)
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1]
        self.U = evecs[:, idx[:14]]
        self.ones = np.ones((96, 1))
        self.H = np.hstack([self.U, self.ones])
        self.prev = np.zeros((batch, 96), dtype=np.float64)

    def step(self, observed):
        B, C = observed.shape
        out = np.zeros((B, C), dtype=np.float64)
        for b in range(B):
            y = observed[b]
            fin = np.isfinite(y)
            if np.sum(fin) < 4:
                out[b] = self.prev[b]
                continue
            med = float(np.median(y[fin]))
            theta = np.zeros(self.H.shape[1], dtype=np.float64)
            theta[-1] = med
            for _ in range(2):
                res = np.where(fin, y - self.H @ theta, 0.0)
                w = np.where(fin, np.minimum(1.0, 2.0 / np.maximum(np.abs(res), 1e-6)), 0.0)
                Hw = self.H * w[:, None]
                LHS = Hw.T @ self.H + np.diag([0.05] * self.U.shape[1] + [1e-6])
                RHS = Hw.T @ np.where(fin, y, 0.0)
                theta = np.linalg.solve(LHS, RHS)
            x_hat = self.U @ theta[:-1]
            res = y - (x_hat + theta[-1])
            clean = fin & (np.abs(res) < 2.0)
            x_out = x_hat.copy()
            x_out[clean] = 0.7 * x_hat[clean] + 0.3 * (y[clean] - theta[-1])
            out[b] = np.clip(x_out, -6.0, 6.0)
        self.prev = out.copy()
        return out
"""

probe_suf = """
class Readout:
    def __init__(self, calibration, velocity, batch):
        self.k = 14
        Xf = past_context(calibration, self.k)
        Vf = velocity.reshape(-1, 2)
        A = Xf.T @ Xf + 250.0 * np.eye(Xf.shape[1])
        self.W = np.linalg.solve(A, Xf.T @ Vf)
        self.buf = None
        self.ema = np.zeros((batch, 2), dtype=np.float64)
        self.t = 0
        self.batch = batch

    def step(self, restored):
        if self.buf is None:
            self.buf = np.repeat(restored[:, None, :], self.k + 1, axis=1)
        else:
            self.buf = np.concatenate([self.buf[:, 1:, :], restored[:, None, :]], axis=1)
        y = self.buf.reshape(self.batch, -1) @ self.W
        self.ema = y if self.t == 0 else 0.65 * y + 0.35 * self.ema
        self.t += 1
        return np.clip(self.ema, -5.0, 5.0)
"""

patch_file(Path("/workspace/core/encoder.py"), enc_suf)
patch_file(Path("/workspace/core/probe.py"), probe_suf)
