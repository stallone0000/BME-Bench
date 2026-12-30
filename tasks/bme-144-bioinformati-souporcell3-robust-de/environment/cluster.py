"""Discovery component of the pooled allele engine."""
import numpy as np


def observations(alt, ref):
    """Pack expressed loci in cell order. cell_data here is the REF fraction."""
    cells = len(alt)
    cell, locus = np.nonzero(alt+ref)
    size = np.bincount(cell, minlength=cells)
    max_loci = int(size.max())
    cell_data = np.zeros((cells, max_loci))
    cell_loci = np.zeros((cells, max_loci), dtype=int)
    weights = np.zeros((cells, max_loci))
    index = np.arange(len(cell))-(np.cumsum(size)-size)[cell]
    ref_c, alt_c = ref[cell,locus], alt[cell,locus]
    cell_data[cell,index] = ref_c/(ref_c+alt_c)
    cell_loci[cell,index] = locus
    weights[cell,index] = 1.0
    return cell_data, cell_loci, weights


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    # TODO replace this uninformative initial state.
    _, _, weights = observations(alt, ref)
    return np.full((k, alt.shape[1]), .5), weights.any(1), np.zeros(k)
