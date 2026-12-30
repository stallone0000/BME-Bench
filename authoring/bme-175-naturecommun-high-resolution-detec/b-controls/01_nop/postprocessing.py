"""Allelic state space, normalized likelihoods and segment export."""
import itertools
from typing import Tuple, List
import numpy as np
from scipy.special import logsumexp


def pairsum(target: int) -> Tuple[List[Tuple[int, int]], int]:
    """
    Find all pairs of integers that sum to target.

    Parameters
    ----------
    target : int
        Target sum

    Returns
    -------
    Tuple[List[Tuple[int, int]], int]
        List of pairs and count of pairs
    """
    vals = list(np.arange(0, target+1))
    vals.extend(vals)
    res = sorted([
        (a, b) for a, b in itertools.combinations(vals, 2)
        if (a + b == target) and (a >= b)
    ])
    res = list(set(res))
    return res, len(res)


STATES = np.array([p for t in range(1, 5) for p in sorted(pairsum(t)[0])
                   if p != (4, 0)], dtype=np.int64)


def infer_ploidy(cn_pool_llk, group):
    """Diploid scale, batched normalization over the state pool."""
    n, m = cn_pool_llk.shape[:2]
    cn_pool_llk = cn_pool_llk.reshape(n, m, -1)
    max_llk = np.max(cn_pool_llk, axis=-1, keepdims=True)
    cn_pool_prob = np.exp(cn_pool_llk - max_llk) / np.exp(
        logsumexp(cn_pool_llk - max_llk, axis=-1, keepdims=True))
    return segment(cn_pool_prob.reshape(n, m, len(STATES), 3), group, STATES.copy())


def merge_adjacent_bins(calls):
    """Export maximal runs in order, inclusive bin indices."""
    merged_segments = []
    for cell, row in enumerate(calls):
        current_start = 0
        current_cn = row[0]
        for end, cn in enumerate(row[1:]):
            if cn != current_cn:
                merged_segments.append((cell, current_start, end, *STATES[current_cn]))
                current_start = end + 1
                current_cn = cn
        merged_segments.append((cell, current_start, len(row)-1, *STATES[current_cn]))
    return np.asarray(merged_segments, dtype=np.int64)


# EDIT BELOW
def segment(prob, group, states):
    """Return integer state indices for all cell-bin pairs."""
    raise NotImplementedError
