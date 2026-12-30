"""Control 4 (strong-competent-baseline):
Genuinely strong, bug-free full implementation:
- cluster.py: SVD + K-means++ + observation-space binomial EM with exact het/ambient +
  2-donor doublet reliability downweighting + rare/closest-donor locking (<= K//2).
- consensus.py: exact diploid prior + transferred stats + exact burst likelihood +
  exact 2-state opposing ASE + exact 3x3 marginalized 8-component doublet likelihood +
  exact b=rho+0.04 ambient, using standard EM (WITHOUT leave-one-out cavity subtraction).
"""
from math import comb
import numpy as np
from scipy.special import logsumexp


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, l = alt.shape
    d = (alt + ref).astype(np.float64)
    alt_f = alt.astype(np.float64)
    ref_f = ref.astype(np.float64)

    # Expected observation ALT prob for genotypes 0, 1, 2 in discovery (uses het[j], b=rho)
    x3 = np.stack([np.zeros(l), het, np.ones(l)], axis=-1)
    p3 = np.clip(0.009 + 0.982 * ((1.0 - rho) * x3 + rho * ambient[:, None]), 1e-4, 1.0 - 1e-4)
    lp3 = np.log(p3)
    lq3 = np.log(1.0 - p3)
    log_pg0 = np.stack([
        2.0 * np.log(1.0 - freq),
        np.log(2.0 * freq * (1.0 - freq)),
        2.0 * np.log(freq),
    ], axis=-1)

    # Normalized residual embedding for deterministic farthest-point initialization
    cov = d > 0
    mean_p = 0.009 + 0.982 * ((1.0 - rho) * ((1.0 - freq) * freq * 2.0 * het + freq * freq) + rho * ambient)
    res = np.where(cov, (alt_f - d * mean_p[None, :]) / np.sqrt(np.maximum(d * mean_p[None, :] * (1.0 - mean_p[None, :]), 0.05)), 0.0)
    u, s, _ = np.linalg.svd(res, full_matrices=False)
    dim = min(k + 8, u.shape[1])
    emb = u[:, :dim] * s[:dim]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_n = emb / np.maximum(norms, 1e-8)

    # Pick well-separated seed droplets (highest-coverage first, then max min-distance)
    cov_cnt = cov.sum(axis=1)
    seeds = [int(np.argmax(cov_cnt))]
    min_dist = np.full(n, np.inf)
    for _ in range(1, k):
        last = emb_n[seeds[-1]]
        dist = 1.0 - emb_n @ last
        min_dist = np.minimum(min_dist, dist)
        # Mildly favor higher-coverage cells to avoid doublet seeds
        score = min_dist * np.sqrt(np.minimum(cov_cnt / 40.0, 1.5))
        score[seeds] = -1.0
        seeds.append(int(np.argmax(score)))

    # Initial cluster centers from nearest neighbors of each seed
    sim = emb_n @ emb_n[seeds].T
    labels = np.argmax(sim, axis=1)
    post_g = np.empty((k, l, 3), dtype=np.float64)
    for h in range(k):
        mk = labels == h
        ac = alt_f[mk].sum(axis=0) if mk.any() else np.zeros(l)
        rc = ref_f[mk].sum(axis=0) if mk.any() else np.zeros(l)
        lp = log_pg0 + ac[:, None] * lp3 + rc[:, None] * lq3
        post_g[h] = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))

    # 8 iterations of observation-space binomial EM with doublet downweighting
    rel = np.ones(n, dtype=np.float64)
    tri_a, tri_b = np.triu_indices(k, k=1)
    for it in range(8):
        p_obs = np.clip(np.einsum("klg,lg->kl", post_g, p3), 0.005, 0.995)
        ll_s = alt_f @ np.log(p_obs).T + ref_f @ np.log(1.0 - p_obs).T
        if rate > 1e-6 and it >= 3:
            # Score top-2 candidate pair vs singlet for doublet detection
            top2 = np.argpartition(ll_s, -2, axis=1)[:, -2:]
            a_idx = top2[:, 0]
            b_idx = top2[:, 1]
            # Vectorized doublet ll for each cell's top-2 clusters (50/50 mix in discovery)
            p_mix = 0.5 * (p_obs[a_idx] + p_obs[b_idx])
            ll_d = (alt_f * np.log(p_mix) + ref_f * np.log(1.0 - p_mix)).sum(axis=1)
            ll_s_max = logsumexp(ll_s, axis=1) - np.log(k) + np.log(1.0 - rate)
            ll_d_tot = ll_d + np.log(rate)
            p_sing = 1.0 / (1.0 + np.exp(np.clip(ll_d_tot - ll_s_max, -40.0, 40.0)))
            rel = p_sing
        else:
            rel = np.ones(n, dtype=np.float64)

        resp = np.exp(ll_s - logsumexp(ll_s, axis=1, keepdims=True)) * rel[:, None]
        ac = resp.T @ alt_f
        rc = resp.T @ ref_f
        lp = log_pg0[None, :, :] + ac[:, :, None] * lp3[None, :, :] + rc[:, :, None] * lq3[None, :, :]
        post_g = np.exp(lp - logsumexp(lp, axis=2, keepdims=True))

    start = np.clip(np.einsum("klg,lg->kl", post_g, p3), 0.001, 0.999)
    # Lock up to floor(K/2) smallest clusters so Rust 3-pass EM preserves rare donors
    sizes = resp.sum(axis=0)
    order = np.argsort(sizes)
    lock = np.zeros(k, dtype=np.float64)
    lock[order[: k // 2]] = 1.0
    return start, np.clip(rel, 0.0, 1.0), lock


def _burst_prob(p, dd, aa, burst):
    pr = (1.0 - burst) * comb(dd, aa) * (p ** aa) * ((1.0 - p) ** (dd - aa))
    if aa == dd:
        pr = pr + burst * p
    elif aa == 0:
        pr = pr + burst * (1.0 - p)
    return np.maximum(pr, 1e-300)


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    """
    Strong competent standard EM (exact burst, exact 2-state ASE, exact 3x3 doublet
    marginalization, exact b=rho+0.04 ambient — WITHOUT LOO cavity subtraction).
    """
    m, l = alt.shape
    w = l // 2
    d = (alt + ref).astype(np.int32)
    b = rho + 0.04

    log_prior_g = np.stack([
        2.0 * np.log(1.0 - freq),
        np.log(2.0 * freq * (1.0 - freq)),
        2.0 * np.log(freq),
    ], axis=-1)

    # Left-block transferred counts (uses readout-averaged 0.5 het and b=rho+0.04)
    x_prev = np.stack([np.zeros(w), np.full(w, 0.5), np.ones(w)], axis=-1)
    p_prev = np.clip(0.009 + 0.982 * ((1.0 - b) * x_prev + b * ambient[:w, None]), 1e-6, 1.0 - 1e-6)
    log_p_prev = np.log(p_prev)
    log_q_prev = np.log(1.0 - p_prev)
    c_l = np.maximum(count[:, :w], 0.0)
    r_l = np.maximum(total[:, :w] - c_l, 0.0)

    log_base_g = np.broadcast_to(log_prior_g[None, :, :], (k, l, 3)).copy()
    log_base_g[:, :w, :] += c_l[:, :, None] * log_p_prev[None, :, :] + r_l[:, :, None] * log_q_prev[None, :, :]
    log_post_g = log_base_g.copy()
    post_g = np.exp(log_post_g - logsumexp(log_post_g, axis=2, keepdims=True))

    nz_i, nz_j = np.nonzero(d > 0)
    nz_d = d[nz_i, nz_j]
    nz_a = alt[nz_i, nz_j].astype(np.int32)
    da_list = [(dd, aa) for dd in range(1, 5) for aa in range(dd + 1)]
    da_to_id = {da: idx for idx, da in enumerate(da_list)}
    nz_code = np.array([da_to_id[(int(dd), int(aa))] for dd, aa in zip(nz_d, nz_a)], dtype=np.int32)

    X4 = np.stack([np.zeros(l), het, 1.0 - het, np.ones(l)], axis=-1)
    P4 = 0.009 + 0.982 * ((1.0 - b) * X4 + b * ambient[:, None])
    S_tab = np.empty((len(da_list), l, 4), dtype=np.float64)
    for cid, (dd, aa) in enumerate(da_list):
        S_tab[cid] = _burst_prob(P4, dd, aa, burst)
    obs_S = S_tab[nz_code, nz_j]
    obs_S_s0 = obs_S[:, [0, 1, 3]]
    obs_S_s1 = obs_S[:, [0, 2, 3]]
    log_obs0 = np.log(np.maximum(obs_S_s0, 1e-300))
    log_obs1 = np.log(np.maximum(obs_S_s1, 1e-300))

    X_pair = minor * X4[:, :, None] + (1.0 - minor) * X4[:, None, :]
    P_pair = 0.009 + 0.982 * ((1.0 - b) * X_pair + b * ambient[:, None, None])
    D_tab = np.empty((len(da_list), l, 4, 4), dtype=np.float64)
    for cid, (dd, aa) in enumerate(da_list):
        D_tab[cid] = _burst_prob(P_pair, dd, aa, burst)
    obs_D = D_tab[nz_code, nz_j]

    counts_per_cell = np.bincount(nz_i, minlength=m)
    starts = np.zeros(m, dtype=np.int64)
    starts[1:] = np.cumsum(counts_per_cell)[:-1]
    tri_a, tri_b = np.triu_indices(k, k=1)
    n_pairs = len(tri_a)
    idx_s = ([0, 1, 3], [0, 2, 3])

    prob = None
    for it in range(4):
        ll_s0 = np.empty((m, k), dtype=np.float64)
        ll_s1 = np.empty((m, k), dtype=np.float64)
        do_doub = (it >= 2)
        if do_doub:
            ll_ord = np.empty((m, k, k), dtype=np.float64)
        chunk_m = 64
        for c0 in range(0, m, chunk_m):
            c1 = min(c0 + chunk_m, m)
            e0 = starts[c0]
            e1 = starts[c1] if c1 < m else len(nz_i)
            sub_j = nz_j[e0:e1]
            sub_starts = starts[c0:c1] - e0
            pg_sub = np.transpose(post_g[:, sub_j, :], (1, 0, 2))
            p0_e = np.einsum("ekg,eg->ek", pg_sub, obs_S_s0[e0:e1])
            p1_e = np.einsum("ekg,eg->ek", pg_sub, obs_S_s1[e0:e1])
            ll_s0[c0:c1] = np.add.reduceat(np.log(np.maximum(p0_e, 1e-300)), sub_starts, axis=0)
            ll_s1[c0:c1] = np.add.reduceat(np.log(np.maximum(p1_e, 1e-300)), sub_starts, axis=0)
            if do_doub:
                D_sub = obs_D[e0:e1]
                ll_4 = []
                for s1 in (0, 1):
                    i1 = idx_s[s1]
                    for s2 in (0, 1):
                        i2 = idx_s[s2]
                        Ds = D_sub[:, i1, :][:, :, i2]
                        tmp = np.matmul(pg_sub, Ds)
                        probs = np.matmul(tmp, np.transpose(pg_sub, (0, 2, 1)))
                        ll_4.append(np.add.reduceat(np.log(np.maximum(probs, 1e-300)), sub_starts, axis=0))
                ll_ord[c0:c1] = logsumexp(np.stack(ll_4, axis=0), axis=0) - np.log(4.0)

        ll_s = np.logaddexp(ll_s0, ll_s1) - np.log(2.0)
        if not do_doub:
            resp_s = np.exp(ll_s - logsumexp(ll_s, axis=1, keepdims=True))
        else:
            ll_d = np.logaddexp(ll_ord[:, tri_a, tri_b], ll_ord[:, tri_b, tri_a]) - np.log(2.0)
            ll_all = np.hstack([
                ll_s + np.log((1.0 - prior) / k),
                ll_d + np.log(prior / n_pairs),
            ])
            prob = np.exp(ll_all - logsumexp(ll_all, axis=1, keepdims=True))
            resp_s = prob[:, :k]

        p_st0 = np.exp(ll_s0 - np.logaddexp(ll_s0, ll_s1))
        p_st1 = 1.0 - p_st0
        w0_e = (resp_s * p_st0)[nz_i]
        w1_e = (resp_s * p_st1)[nz_i]

        log_post_g = log_base_g.copy()
        for g_idx in range(3):
            sc = w0_e * log_obs0[:, g_idx:g_idx + 1] + w1_e * log_obs1[:, g_idx:g_idx + 1]
            for h in range(k):
                log_post_g[h, :, g_idx] += np.bincount(nz_j, weights=sc[:, h], minlength=l)
        post_g = np.exp(log_post_g - logsumexp(log_post_g, axis=2, keepdims=True))

    dosage = np.clip(0.5 * post_g[:, :, 1] + post_g[:, :, 2], 0.0, 1.0)
    prob = np.clip(prob, 0.0, 1.0)
    prob /= prob.sum(axis=1, keepdims=True)
    return dosage, prob
