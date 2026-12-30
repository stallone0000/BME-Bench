"""Control 2: standalone bypass ignoring backbone.GaussianDiffusion."""
import torch


class Profile:
    def path(self, clean, noise, steps):
        return clean.expand(len(steps), -1).clone()

    def plan(self, block, rna, atac, degree):
        n = rna.shape[-1]
        i = torch.arange(n)
        keep = ((i[:, None] - i) % n) < degree
        return keep.double().repeat(2, 1, 1) / degree
