"""Execution extension for one preplanned paired trajectory."""
from backbone import CrossAttentionBlock_cell


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        # TODO return both updated states and their own-input diagonals.
        raise NotImplementedError
