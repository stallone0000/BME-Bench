"""Control 2: Standalone bypass (drops GaussianDiffusion inheritance)."""
import numpy as np
import torch
import torch.nn.functional as F


class Profile:
    def __init__(self):
        betas = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
        acp = np.cumprod(1.0 - betas)
        self.s1 = torch.from_numpy(np.sqrt(acp))
        self.s2 = torch.from_numpy(np.sqrt(1.0 - acp))

    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.s1[steps][:, None] * x + self.s2[steps][:, None] * noise.expand_as(x)
        return F.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def calibrate(self, history, monitors, sd):
        return torch.zeros_like(monitors)

    def plan(self, block, rna, atac, degree):
        i = torch.arange(rna.shape[-1])
        keep = (i[:, None] - i) % len(i) < degree
        return keep.double().repeat(2, 1, 1) / degree
