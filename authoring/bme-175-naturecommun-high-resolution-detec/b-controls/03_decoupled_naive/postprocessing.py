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
from numba import njit

@njit(cache=False)
def _viterbi_7state(log_e, stay_bg, enter_alt, stay_alt, exit_alt):
    # Strictly enforces min-len >= 3 and >= 1 background bin between distinct events
    # States: 0 = BG(1,1); for each altered k in 0..5: 3 sub-states (len1, len2, len>=3)
    # Total 1 + 18 = 19 states
    c, m, _ = log_e.shape
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    out = np.ones((c, m), dtype=np.int64)
    n_st = 19
    neg_inf = -1e30

    for ci in range(c):
        dp = np.full(n_st, neg_inf)
        bp = np.zeros((m, n_st), dtype=np.int64)
        # bin 0: can start in BG or len1 of any altered state
        dp[0] = log_e[ci, 0, 1]
        for k in range(6):
            dp[1 + 3 * k] = log_e[ci, 0, alt_map[k]] + enter_alt

        for j in range(1, m):
            ndp = np.full(n_st, neg_inf)
            # Transitions into BG (0): from BG (0) or from any len>=3 (1 + 3*k + 2)
            best_v = dp[0] + stay_bg
            best_p = 0
            for k in range(6):
                src = 1 + 3 * k + 2
                v = dp[src] + exit_alt
                if v > best_v:
                    best_v = v
                    best_p = src
            ndp[0] = best_v + log_e[ci, j, 1]
            bp[j, 0] = best_p

            for k in range(6):
                em = log_e[ci, j, alt_map[k]]
                s1 = 1 + 3 * k
                s2 = s1 + 1
                s3 = s1 + 2
                # len1 only from BG
                ndp[s1] = dp[0] + enter_alt + em
                bp[j, s1] = 0
                # len2 only from len1
                ndp[s2] = dp[s1] + em
                bp[j, s2] = s1
                # len>=3 from len2 or len>=3
                v2 = dp[s2]
                v3 = dp[s3] + stay_alt
                if v2 >= v3:
                    ndp[s3] = v2 + em
                    bp[j, s3] = s2
                else:
                    ndp[s3] = v3 + em
                    bp[j, s3] = s3
            dp = ndp

        # Terminal valid states: BG (0) or len>=3 (1 + 3*k + 2)
        best_s = 0
        best_v = dp[0]
        for k in range(6):
            s3 = 1 + 3 * k + 2
            if dp[s3] > best_v:
                best_v = dp[s3]
                best_s = s3

        cur = best_s
        for j in range(m - 1, -1, -1):
            if cur == 0:
                out[ci, j] = 1
            else:
                out[ci, j] = alt_map[(cur - 1) // 3]
            cur = bp[j, cur]
    return out

def segment(prob, group, states):
    # Collapses amp axis and ignores lineage group
    p7 = np.maximum(prob.sum(axis=-1), 1e-300)
    log_e = np.log(p7)
    return _viterbi_7state(log_e, -0.003, -8.0, -0.04, -3.2)
