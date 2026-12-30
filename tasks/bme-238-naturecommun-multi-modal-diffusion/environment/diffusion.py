"""Planning extension for profiling paired cells on a fixed noise path."""
import torch
from backbone import GaussianDiffusion


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def calibrate(self, history, monitors, sd):
        # Return shared and assay-specific offsets, in that order.
        return torch.zeros_like(monitors)

    def plan(self, block, rna, atac, degree):
        # Replace this layout with a per-cell plan.
        i = torch.arange(rna.shape[-1])
        keep = (i[:, None] - i) % len(i) < degree
        return keep.double().repeat(2, 1, 1) / degree
