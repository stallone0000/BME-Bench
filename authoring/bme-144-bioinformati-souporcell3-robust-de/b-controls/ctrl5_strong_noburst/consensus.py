"""Control 5 (strong-competent-with-minor-no-burst): exact diploid posterior + minor + rho+0.04 + genotype marginalization, only omitting burst."""
import numpy as np
from scipy.special import logsumexp
from math import comb

EPS = 0.009


def _obs_p(e, amb, rho):
    p_pre = (1.0 - rho) * e + rho * amb
    return np.clip(EPS + (1.0 - 2.0 * EPS) * p_pre, 1e-12, 1.0 - 1e-12)


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    l = len(freq)
    m = len(alt)
    t_pos = np.maximum(total, 0.0)
    c_pos = np.clip(count, 0.0, t_pos)

    e_g = np.stack([np.zeros(l), het, np.ones(l)], axis=0)
    p_disc = _obs_p(e_g, ambient[None, :], rho)
    log_prior_g = np.stack([
        2.0 * np.log(np.clip(1.0 - freq, 1e-12, 1.0)),
        np.log(2.0) + np.log(np.clip(freq, 1e-12, 1.0)) + np.log(np.clip(1.0 - freq, 1e-12, 1.0)),
        2.0 * np.log(np.clip(freq, 1e-12, 1.0)),
    ], axis=0)
    ll_g = (
        c_pos[:, None, :] * np.log(p_disc[None, :, :])
        + (t_pos - c_pos)[:, None, :] * np.log(1.0 - p_disc[None, :, :])
        + log_prior_g[None, :, :]
    )
    ll_g -= logsumexp(ll_g, axis=1, keepdims=True)
    post_g = np.exp(ll_g)
    dosage = np.clip(0.5 * post_g[:, 1, :] + post_g[:, 2, :], 0.0, 1.0)

    # Full Bayesian marginalization over diploid genotypes + exact minor + rho+0.04,
    # EXCEPT uses standard independent Binomial reads (ignoring burst = 0).
    rho_r = rho + 0.04
    ar_list = [(a, r) for n_ in range(1, 5) for a in range(n_ + 1) for r in [n_ - a]]
    ar_map = np.full((5, 5), -1, dtype=np.int32)
    ar_comb = np.zeros(len(ar_list))
    for idx, (a, r) in enumerate(ar_list):
        ar_map[a, r] = idx
        ar_comb[idx] = comb(a + r, a)

    def binom_table(p_arr):
        out = np.empty(p_arr.shape + (len(ar_list),), dtype=np.float64)
        q_arr = 1.0 - p_arr
        for idx, (a, r) in enumerate(ar_list):
            out[..., idx] = ar_comb[idx] * (p_arr ** a) * (q_arr ** r)
        return out

    p_sing_g = _obs_p(e_g, ambient[None, :], rho_r)
    lik_sing_g = binom_table(p_sing_g)
    lik_sing = np.einsum("kgl,glc->klc", post_g, lik_sing_g)
    log_lik_sing = np.log(np.clip(lik_sing, 1e-300, 1.0))

    e_dub = minor * e_g[:, None, :] + (1.0 - minor) * e_g[None, :, :]
    lik_dub_gg = binom_table(_obs_p(e_dub, ambient[None, None, :], rho_r))

    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    n_pairs = len(pairs)
    pa = np.array([x[0] for x in pairs])
    pb = np.array([x[1] for x in pairs])

    probs = np.zeros((m, k + n_pairs), dtype=np.float64)
    log_p_sing = np.log(max(1.0 - prior, 1e-12)) - np.log(k)
    log_p_dub = np.log(max(prior, 1e-12)) - np.log(n_pairs) - np.log(2.0)

    post_lk3 = np.ascontiguousarray(post_g.transpose(2, 0, 1))
    lik_l14 = np.ascontiguousarray(lik_dub_gg.transpose(2, 3, 0, 1))
    for i in range(m):
        cols = np.nonzero(alt[i] + ref[i])[0]
        if len(cols) == 0:
            ll_s = np.full(k, log_p_sing)
            ll_d = np.full(n_pairs, log_p_dub + np.log(2.0))
        else:
            codes = ar_map[alt[i, cols], ref[i, cols]]
            ll_s = log_p_sing + log_lik_sing[:, cols, codes].sum(axis=1)
            A = post_lk3[cols]
            M_mat = lik_l14[cols, codes]
            L_mat = (A @ M_mat) @ A.transpose(0, 2, 1)
            log_L = np.log(np.clip(L_mat, 1e-300, 1.0)).sum(axis=0)
            ll_d = log_p_dub + np.logaddexp(log_L[pa, pb], log_L[pb, pa])
        ll_all = np.concatenate([ll_s, ll_d])
        ll_all -= logsumexp(ll_all)
        p_row = np.exp(ll_all)
        probs[i] = p_row / p_row.sum()
    return dosage, probs
