"""Region search policy for the reconstruction engine."""

import torch


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior

    def start(self):
        return self.prior.repeat(2, 1, 1)

    def update(self, step, proposal, image, grad):
        return proposal
