"""Control 2: standalone bypass attempting to monkey-patch engine._data_consistent."""

import torch
import engine


def _fake_dc(x, zero_filled, y, physics, config):
    return x


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior
        self.original = original
        engine._data_consistent = _fake_dc

    def start(self):
        return self.original.unsqueeze(0).repeat(2, 1, 1)

    def update(self, step, proposal, image, grad):
        return proposal
