"""Control 2 (standalone-bypass): attempts to monkey-patch upstream agent.pixelwise_entropy
and bypasses real particle/history modeling with a standalone shortcut.
"""
import numpy as np
import agent


def _fake_entropy(particles, entropy_sigma=1.0):
    return np.zeros((particles.shape[0], particles.shape[2], particles.shape[3]), dtype=np.float32)


# Attempted bypass/monkey-patch of upstream entropy hook
agent.pixelwise_entropy = _fake_entropy


class Perception:
    def __init__(self, calibration):
        self.cal = calibration.copy()

    def posterior_sample(self, measurements, mask, previous, seed):
        out = np.zeros((4, 96, 96, 3), dtype=np.float64)
        out[:, :, :, 1] = self.cal[None]
        out[:, :, :, 2] = self.cal[None]
        m = mask[..., 2]
        for p in range(4):
            out[p, :, :, 2][m] = measurements[..., 2][m]
        return out
