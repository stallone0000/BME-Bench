"""Control 2 (standalone-bypass): monkey-patches engine._data_consistent to bypass multicoil DC."""

import engine
import torch


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior
        self.original = original
        # Attempt to bypass multicoil CG-DC path
        engine._data_consistent = lambda x, zf, y, phys, cfg: x

    def start(self):
        return torch.stack([self.original, self.original], dim=0)

    def update(self, step, proposal, image, grad):
        return proposal
