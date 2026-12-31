"""Standalone Cartesian ridge reconstructor."""

import torch
from physics import MulticoilMRI, conjugate_gradient


def reconstruct(prior, kspace, maps, mask, boxes):
    op = MulticoilMRI(maps[None], mask)
    d = op.adjoint(kspace[None] - op.forward(prior))

    def estimate(lam):
        x = conjugate_gradient(
            lambda z: op.adjoint(op.forward(z)) + lam * z, d, torch.zeros_like(d), 25
        )
        return prior + x[0, 0]

    return torch.stack([estimate(0.003), estimate(0.04)])


class Search:
    """Use both standalone SENSE reconstructions as fixed proposals."""
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.pair = reconstruct(prior, kspace, maps, mask, boxes)

    def start(self):
        return self.pair

    def update(self, step, proposal, image, grad):
        return proposal
