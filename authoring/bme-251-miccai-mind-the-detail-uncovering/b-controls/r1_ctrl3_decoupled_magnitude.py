"""Control 3 (decoupled/naive): uses engine magnitude gradient ascent inside boxes without phase/drift/DC modeling."""

import torch


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior
        self.original = original
        self.boxes = boxes
        H, W = prior.shape
        self.box_mask = torch.zeros((H, W), dtype=torch.float32)
        for l, t, r, b in boxes.tolist():
            self.box_mask[t:b, l:r] = 1.0
        abs_p = prior.abs()
        self.phasor = torch.where(abs_p > 0, prior / abs_p.clamp_min(1e-8), torch.ones_like(prior))

    def start(self):
        # Naive perturbation along original - prior restricted to boxes
        diff = (self.original - self.prior) * self.box_mask
        return torch.stack([self.original + 0.25 * diff, self.original - 0.25 * diff], dim=0)

    def update(self, step, proposal, image, grad):
        # Decoupled magnitude-gradient step inside boxes ignoring Q vs D and DC attenuation
        g = grad * self.box_mask
        gn = torch.linalg.vector_norm(g)
        if gn > 1e-8:
            proposal = proposal + 0.15 * (g / gn)
        return proposal.to(torch.complex64)
