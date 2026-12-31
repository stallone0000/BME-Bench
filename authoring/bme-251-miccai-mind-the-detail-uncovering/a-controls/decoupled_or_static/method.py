import torch
from physics import MulticoilMRI, conjugate_gradient


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        op = MulticoilMRI(maps[None], mask)
        d = op.adjoint(kspace[None] - op.forward(prior))
        self.p = prior
        self.change = conjugate_gradient(
            lambda z: op.adjoint(op.forward(z)) + 0.025 * z, d, torch.zeros_like(d), 24
        )[0, 0]
        self.roi = torch.zeros_like(mask).expand_as(prior).clone()
        for l, t, r, b in boxes:
            self.roi[t:b, l:r] = 1

    def start(self):
        return torch.stack([self.p + self.change * (1 + s * self.roi) for s in (0.7, -0.7)])

    def update(self, step, proposal, image, grad):
        return proposal
