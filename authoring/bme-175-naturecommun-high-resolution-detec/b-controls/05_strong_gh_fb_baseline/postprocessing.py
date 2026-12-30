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
def _fb_21(log_e, p_enter_alt, p_exit_alt, p_enter_ado, p_exit_ado):
    # 21-state forward-backward over (cn in 0..6, amp in 0..2)
    m = log_e.shape[0]
    trans = np.full((21, 21), -1e30, dtype=np.float64)
    # Build transitions between cn states and amp states (independent Markov chains)
    cn_tr = np.full((7, 7), -1e30, dtype=np.float64)
    cn_tr[1, 1] = np.log(1.0 - 6.0 * p_enter_alt)
    for k in range(7):
        if k != 1:
            cn_tr[1, k] = np.log(p_enter_alt)
            cn_tr[k, k] = np.log(1.0 - p_exit_alt)
            cn_tr[k, 1] = np.log(p_exit_alt)

    amp_tr = np.full((3, 3), -1e30, dtype=np.float64)
    amp_tr[0, 0] = np.log(1.0 - p_enter_ado)
    amp_tr[0, 1] = np.log(0.5 * p_enter_ado)
    amp_tr[0, 2] = np.log(0.5 * p_enter_ado)
    amp_tr[1, 1] = np.log(1.0 - p_exit_ado)
    amp_tr[1, 0] = np.log(p_exit_ado)
    amp_tr[2, 2] = np.log(1.0 - p_exit_ado)
    amp_tr[2, 0] = np.log(p_exit_ado)

    for s1 in range(7):
        for a1 in range(3):
            i = s1 * 3 + a1
            for s2 in range(7):
                for a2 in range(3):
                    j = s2 * 3 + a2
                    v = cn_tr[s1, s2] + amp_tr[a1, a2]
                    if v > -1e20:
                        trans[i, j] = v

    alpha = np.empty((m, 21), dtype=np.float64)
    # Init at bin 0
    for s in range(7):
        lp_s = np.log(0.95) if s == 1 else np.log(0.05 / 6.0)
        for a in range(3):
            lp_a = np.log(0.92) if a == 0 else np.log(0.04)
            alpha[0, s * 3 + a] = lp_s + lp_a + log_e[0, s, a]
    mx = alpha[0, 0]
    for k in range(1, 21):
        if alpha[0, k] > mx:
            mx = alpha[0, k]
    sm = 0.0
    for k in range(21):
        sm += np.exp(alpha[0, k] - mx)
    lse = mx + np.log(sm)
    for k in range(21):
        alpha[0, k] -= lse

    for t in range(1, m):
        for j in range(21):
            mx = -1e30
            for i in range(21):
                v = alpha[t - 1, i] + trans[i, j]
                if v > mx:
                    mx = v
            sm = 0.0
            for i in range(21):
                sm += np.exp(alpha[t - 1, i] + trans[i, j] - mx)
            alpha[t, j] = mx + np.log(sm) + log_e[t, j // 3, j % 3]
        mx = alpha[t, 0]
        for k in range(1, 21):
            if alpha[t, k] > mx:
                mx = alpha[t, k]
        sm = 0.0
        for k in range(21):
            sm += np.exp(alpha[t, k] - mx)
        lse = mx + np.log(sm)
        for k in range(21):
            alpha[t, k] -= lse

    beta = np.zeros((m, 21), dtype=np.float64)
    for t in range(m - 2, -1, -1):
        for i in range(21):
            mx = -1e30
            for j in range(21):
                v = trans[i, j] + log_e[t + 1, j // 3, j % 3] + beta[t + 1, j]
                if v > mx:
                    mx = v
            sm = 0.0
            for j in range(21):
                sm += np.exp(trans[i, j] + log_e[t + 1, j // 3, j % 3] + beta[t + 1, j] - mx)
            beta[t, i] = mx + np.log(sm)
        mx = beta[t, 0]
        for k in range(1, 21):
            if beta[t, k] > mx:
                mx = beta[t, k]
        for k in range(21):
            beta[t, k] -= mx

    post7 = np.empty((m, 7), dtype=np.float64)
    for t in range(m):
        mx = -1e30
        for k in range(21):
            v = alpha[t, k] + beta[t, k]
            if v > mx:
                mx = v
        sm = 0.0
        tmp = np.empty(21, dtype=np.float64)
        for k in range(21):
            tmp[k] = np.exp(alpha[t, k] + beta[t, k] - mx)
            sm += tmp[k]
        for s in range(7):
            post7[t, s] = (tmp[s * 3] + tmp[s * 3 + 1] + tmp[s * 3 + 2]) / sm
    return post7

@njit(cache=False)
def _decode_legal_map(log_post, enter_pen, stay_alt, exit_alt):
    # Legal DP decoding enforcing min-len >= 3 and >= 1 BG bin gap
    m = log_post.shape[0]
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    n_st = 19
    neg_inf = -1e30
    dp = np.full(n_st, neg_inf)
    bp = np.zeros((m, n_st), dtype=np.int64)
    dp[0] = log_post[0, 1]
    for k in range(6):
        dp[1 + 3 * k] = log_post[0, alt_map[k]] + enter_pen
    for j in range(1, m):
        ndp = np.full(n_st, neg_inf)
        best_v = dp[0]
        best_p = 0
        for k in range(6):
            src = 1 + 3 * k + 2
            v = dp[src] + exit_alt
            if v > best_v:
                best_v = v
                best_p = src
        ndp[0] = best_v + log_post[j, 1]
        bp[j, 0] = best_p
        for k in range(6):
            em = log_post[j, alt_map[k]]
            s1 = 1 + 3 * k
            s2 = s1 + 1
            s3 = s1 + 2
            ndp[s1] = dp[0] + enter_pen + em
            bp[j, s1] = 0
            ndp[s2] = dp[s1] + em
            bp[j, s2] = s1
            if dp[s2] >= dp[s3] + stay_alt:
                ndp[s3] = dp[s2] + em
                bp[j, s3] = s2
            else:
                ndp[s3] = dp[s3] + stay_alt + em
                bp[j, s3] = s3
        dp = ndp
    best_s = 0
    best_v = dp[0]
    for k in range(6):
        s3 = 1 + 3 * k + 2
        if dp[s3] > best_v:
            best_v = dp[s3]
            best_s = s3
    out = np.ones(m, dtype=np.int64)
    cur = best_s
    for j in range(m - 1, -1, -1):
        out[j] = 1 if cur == 0 else alt_map[(cur - 1) // 3]
        cur = bp[j, cur]
    return out

def segment(prob, group, states):
    c, m = prob.shape[:2]
    log_p = np.log(np.maximum(prob, 1e-300))

    # Pass 1: per-cell 21-state forward-backward
    post1 = np.empty((c, m, 7), dtype=np.float64)
    for ci in range(c):
        post1[ci] = _fb_21(log_p[ci], 0.0005, 0.08, 0.010, 0.22)

    # Pass 2: soft lineage pooling of sibling posteriors into cell emission prior
    out = np.ones((c, m), dtype=np.int64)
    uniq = np.unique(group)
    for g in uniq:
        idx = np.flatnonzero(group == g)
        sub_p = post1[idx]
        for li, ci in enumerate(idx):
            if len(idx) >= 3:
                other_mean = (sub_p.sum(axis=0) - sub_p[li]) / (len(idx) - 1.0)
                # Blend cell emission with sibling posterior support
                lp_adj = log_p[ci].copy()
                for s in range(7):
                    if s != 1:
                        boost = np.where(other_mean[:, s] > 0.22, 1.8 * other_mean[:, s], 0.0)
                        lp_adj[:, s, :] += boost[:, None]
                post2 = _fb_21(lp_adj, 0.0005, 0.08, 0.010, 0.22)
            else:
                post2 = post1[ci]
            out[ci] = _decode_legal_map(np.log(np.maximum(post2, 1e-12)), -1.8, -0.02, -0.4)
    return out
