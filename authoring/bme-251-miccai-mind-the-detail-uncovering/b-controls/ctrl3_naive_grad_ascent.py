"""Control 3: naive decoupled diversity gradient ascent from engine's initial reconstruction."""

import torch


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior
        self.original = original
        self.boxes = boxes

    def start(self):
        H, W = self.prior.shape
        mask_b = torch.zeros((H, W), dtype=torch.float32)
        for l, t, r, b in self.boxes.tolist():
            mask_b[t:b, l:r] = 1.0
        diff = (self.original - self.prior) * mask_b
        return torch.stack([self.original - 0.20 * diff, self.original + 0.20 * diff])

    def update(self, step, proposal, image, grad):
        gnorm = float(torch.linalg.norm(grad))
        if gnorm > 1e-8:
            return proposal + (0.08 / gnorm) * grad
        return proposal
