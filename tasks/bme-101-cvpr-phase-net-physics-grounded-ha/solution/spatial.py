import numpy as np
from torch import nn


class SpatialAttentionHead(nn.Module):
    """Joint site calibration with a separate unknown intercept at each time."""
    def __init__(self, in_channels):
        super().__init__()
        self.i = 0
        y, x = np.indices((8, 8))
        self.angle = 2*np.pi*(x-y).ravel()/7
        self.design = np.zeros((64, 130))
        self.beta = np.r_[np.full(64, .48), np.zeros(66)]
        self.normal = np.diag(np.repeat([30., 6., 640.], [64, 64, 2]))
        self.rhs = self.normal @ self.beta

    def forward(self, frame):
        cells = frame.reshape(64, 8)
        j = np.flatnonzero(cells[:, 0])
        phase = self.angle[j] + self.i*(2*np.pi*1.18/30)
        self.i += 1
        if not len(j):
            return np.zeros((8, 8))
        obs = cells[j]
        r, g, b = -np.log(obs[:, :3]/obs[:, 3:6]).T
        pulse = (g-.5*(r+b))/obs[:, 6]
        precision = obs[:, 7]**-2
        self.design[j, j] = (r+b)/.064
        self.design[j, j+64] = (r-b)/.038
        self.design[j, -2] = np.sin(phase)
        self.design[j, -1] = np.cos(phase)
        X = self.design[j]
        # Remove the common signal before accumulating sufficient statistics.
        weighted = precision[:, None]*X
        weighted -= np.outer(precision/precision.sum(), weighted.sum(0))
        self.normal += X.T @ weighted
        self.rhs += weighted.T @ pulse
        if self.i % 12 == 0:
            self.beta = np.linalg.solve(self.normal, self.rhs)
        leak = X @ self.beta
        target = precision @ (pulse-leak)/precision.sum()

        # Exponential tilting controls signed readout bias while retaining
        # most of the mass on low-interference cells. Cap each allocation.
        u = pulse-target
        logits = -0.5*(leak/.036)**2
        tilt = 0.
        for _ in range(7):
            a = logits + tilt*u
            weights = np.exp((a-a.max()).clip(-38, 0))
            order = weights.argsort()[::-1]
            tail = weights[order][::-1].cumsum()[::-1][:7]
            scale = np.max((1-.159*np.arange(7))/tail)
            w = np.minimum(.159, weights*scale)
            free = w*(w < .159)
            center = free @ u/free.sum()
            gradient = free @ ((u-center)**2)
            tilt -= np.clip((w @ u)/(gradient+.0001), -4, 4)
        result = np.zeros(64)
        result[j] = np.log(w.clip(1e-16))
        return result.reshape(8, 8)
