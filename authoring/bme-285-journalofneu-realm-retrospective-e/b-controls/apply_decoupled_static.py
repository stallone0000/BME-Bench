#!/usr/bin/env python3
"""Control 3: Decoupled / static / naive (median CAR + clip + 0-fill missing; instantaneous k=0 Ridge readout)."""
from pathlib import Path
from patch_util import patch_file

enc_suf = """
class Recovery:
    def __init__(self, calibration, batch):
        self.batch = batch

    def step(self, observed):
        B, C = observed.shape
        out = np.zeros((B, C), dtype=np.float64)
        for b in range(B):
            y = observed[b]
            fin = np.isfinite(y)
            if np.any(fin):
                med = np.median(y[fin])
                yc = np.where(fin, y - med, 0.0)
                out[b] = np.clip(yc, -6.0, 6.0)
        return out
"""

probe_suf = """
class Readout:
    def __init__(self, calibration, velocity, batch):
        Xf = calibration.reshape(-1, 96)
        Vf = velocity.reshape(-1, 2)
        self.W = np.linalg.solve(Xf.T @ Xf + 50.0 * np.eye(96), Xf.T @ Vf)

    def step(self, restored):
        return np.clip(restored @ self.W, -5.0, 5.0)
"""

patch_file(Path("/workspace/core/encoder.py"), enc_suf)
patch_file(Path("/workspace/core/probe.py"), probe_suf)
