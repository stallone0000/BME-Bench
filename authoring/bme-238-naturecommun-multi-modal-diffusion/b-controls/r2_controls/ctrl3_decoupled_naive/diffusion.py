"""Control 3: Decoupled naive calibration (50/50 split of monitor mean) + static circular plan."""
import torch
from backbone import GaussianDiffusion


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def calibrate(self, history, monitors, sd):
        avg = monitors.mean(dim=0)
        return torch.stack([0.5 * avg, 0.5 * avg], dim=0)

    def plan(self, block, rna, atac, degree):
        i = torch.arange(rna.shape[-1])
        keep = (i[:, None] - i) % len(i) < degree
        return keep.double().repeat(2, 1, 1) / degree
