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
def _viterbi_21_cell(log_e, bonus_alt, enter_alt, stay_alt, exit_alt, enter_ado, stay_ado, exit_ado):
    # Persistent dropout modeled inside BG (3 states: amp 0,1,2) AND
    # each of 6 altered states has 3 run-length states (len1, len2, len>=3)
    # where within altered states we use max over amp (with small ado penalty) for speed.
    # States: 0=BG_a0, 1=BG_a1, 2=BG_a2; then for k=0..5: s1=3+3k, s2=4+3k, s3=5+3k
    m = log_e.shape[0]
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    n_st = 21
    neg_inf = -1e30

    dp = np.full(n_st, neg_inf)
    bp = np.zeros((m, n_st), dtype=np.int64)

    # Precompute best altered emission (allowing dropout inside two-homolog altered states with penalty)
    alt_em = np.empty((m, 6), dtype=np.float64)
    for j in range(m):
        for k in range(6):
            si = alt_map[k]
            v0 = log_e[j, si, 0]
            v1 = log_e[j, si, 1] + enter_ado
            v2 = log_e[j, si, 2] + enter_ado
            mv = v0
            if v1 > mv:
                mv = v1
            if v2 > mv:
                mv = v2
            alt_em[j, k] = mv + bonus_alt[j, k]

    # Bin 0
    dp[0] = log_e[0, 1, 0]
    dp[1] = log_e[0, 1, 1] + enter_ado
    dp[2] = log_e[0, 1, 2] + enter_ado
    for k in range(6):
        dp[3 + 3 * k] = alt_em[0, k] + enter_alt

    for j in range(1, m):
        ndp = np.full(n_st, neg_inf)

        # BG amp=0: from BG_a0, BG_a1/a2 (exit_ado), or any alt len>=3 (exit_alt)
        best_v = dp[0]
        best_p = 0
        for a_prev in (1, 2):
            v = dp[a_prev] + exit_ado
            if v > best_v:
                best_v = v
                best_p = a_prev
        for k in range(6):
            src = 5 + 3 * k
            v = dp[src] + exit_alt
            if v > best_v:
                best_v = v
                best_p = src
        ndp[0] = best_v + log_e[j, 1, 0]
        bp[j, 0] = best_p

        # BG amp=1, 2: from BG_a0 (enter_ado) or stay in same amp (stay_ado)
        for ai in (1, 2):
            v_enter = dp[0] + enter_ado
            v_stay = dp[ai] + stay_ado
            if v_stay >= v_enter:
                ndp[ai] = v_stay + log_e[j, 1, ai]
                bp[j, ai] = ai
            else:
                ndp[ai] = v_enter + log_e[j, 1, ai]
                bp[j, ai] = 0

        # Best BG predecessor for entering an altered state
        bg_best_v = dp[0]
        bg_best_p = 0
        if dp[1] > bg_best_v:
            bg_best_v = dp[1]
            bg_best_p = 1
        if dp[2] > bg_best_v:
            bg_best_v = dp[2]
            bg_best_p = 2

        for k in range(6):
            em = alt_em[j, k]
            s1 = 3 + 3 * k
            s2 = s1 + 1
            s3 = s1 + 2
            ndp[s1] = bg_best_v + enter_alt + em
            bp[j, s1] = bg_best_p
            ndp[s2] = dp[s1] + em
            bp[j, s2] = s1
            v2 = dp[s2]
            v3 = dp[s3] + stay_alt
            if v2 >= v3:
                ndp[s3] = v2 + em
                bp[j, s3] = s2
            else:
                ndp[s3] = v3 + em
                bp[j, s3] = s3
        dp = ndp

    # Valid terminal states: BG (0,1,2) or len>=3 (5 + 3*k)
    best_s = 0
    best_v = dp[0]
    for s_cand in (1, 2):
        if dp[s_cand] > best_v:
            best_v = dp[s_cand]
            best_s = s_cand
    for k in range(6):
        s3 = 5 + 3 * k
        if dp[s3] > best_v:
            best_v = dp[s3]
            best_s = s3

    out = np.ones(m, dtype=np.int64)
    cur = best_s
    for j in range(m - 1, -1, -1):
        if cur < 3:
            out[j] = 1
        else:
            out[j] = alt_map[(cur - 3) // 3]
        cur = bp[j, cur]
    return out


def segment(prob, group, states):
    c, m = prob.shape[:2]
    log_p = np.log(np.maximum(prob, 1e-300))
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)

    # Pass 1: independent per-cell 21-state Viterbi with persistent dropout
    zero_bonus = np.zeros((m, 6), dtype=np.float64)
    pass1 = np.ones((c, m), dtype=np.int64)
    for ci in range(c):
        pass1[ci] = _viterbi_21_cell(log_p[ci], zero_bonus, -9.5, -0.04, -3.2, -4.5, -0.22, -1.6)

    # Pass 2: heuristic lineage sharing (if >= 2 other cells in lineage called altered state k
    # at bin j, give a moderate per-bin bonus; re-run Viterbi)
    out = np.ones((c, m), dtype=np.int64)
    uniq_groups = np.unique(group)
    for g in uniq_groups:
        idx = np.flatnonzero(group == g)
        if len(idx) < 3:
            out[idx] = pass1[idx]
            continue
        sub = pass1[idx]
        for local_i, ci in enumerate(idx):
            bonus = np.zeros((m, 6), dtype=np.float64)
            for k in range(6):
                si = alt_map[k]
                other_cnt = np.sum(sub == si, axis=0) - (sub[local_i] == si).astype(np.int64)
                # Standard heuristic bonus when >= 2 siblings support the same altered state
                bonus[:, k] = np.where(other_cnt >= 2, 1.2 + 0.35 * np.minimum(other_cnt - 2, 4), 0.0)
            out[ci] = _viterbi_21_cell(log_p[ci], bonus, -9.5, -0.04, -3.2, -4.5, -0.22, -1.6)
    return out
