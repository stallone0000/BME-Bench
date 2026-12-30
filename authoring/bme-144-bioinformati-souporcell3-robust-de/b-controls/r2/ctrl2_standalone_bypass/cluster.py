"""Control 2: Standalone bypass ignoring proper discovery weighting/locks."""
import numpy as np


def observations(alt, ref):
    cells = len(alt)
    cell, locus = np.nonzero(alt + ref)
    size = np.bincount(cell, minlength=cells)
    max_loci = int(size.max()) if len(cell) else 1
    cell_data = np.zeros((cells, max_loci))
    cell_loci = np.zeros((cells, max_loci), dtype=int)
    weights = np.zeros((cells, max_loci))
    if len(cell):
        index = np.arange(len(cell)) - (np.cumsum(size) - size)[cell]
        ref_c, alt_c = ref[cell, locus], alt[cell, locus]
        cell_data[cell, index] = ref_c / (ref_c + alt_c)
        cell_loci[cell, index] = locus
        weights[cell, index] = 1.0
    return cell_data, cell_loci, weights


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    # Naive unweighted k-means on raw allele fractions, no doublet reliability, no locks.
    n, l = alt.shape
    d = (alt + ref).astype(np.float64)
    frac = np.where(d > 0, alt / np.maximum(d, 1.0), freq[None, :])
    rng = np.random.default_rng(7)
    centers = frac[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(10):
        dist = np.sum((frac[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lbl = dist.argmin(axis=1)
        for h in range(k):
            m = lbl == h
            if m.any():
                centers[h] = frac[m].mean(axis=0)
    return np.clip(centers, 0.001, 0.999), np.ones(n, dtype=np.float64), np.zeros(k, dtype=np.float64)
