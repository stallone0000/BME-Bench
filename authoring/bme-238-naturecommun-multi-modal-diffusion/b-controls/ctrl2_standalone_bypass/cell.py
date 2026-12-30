"""Control 2: standalone bypass ignoring backbone inheritance and sparse certificate."""
import torch


class Cell:
    def __init__(self):
        self.feature_dim = 64

    def double(self):
        return self

    def eval(self):
        return self

    def sparse(self, rna, atac, mask):
        return rna.clone(), atac.clone(), torch.ones_like(rna), torch.ones_like(atac)
