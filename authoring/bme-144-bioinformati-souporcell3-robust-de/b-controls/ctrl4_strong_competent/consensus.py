"""Control 4 (strong-competent-baseline): exact diploid Bayes dosage, but classical independent Binomial readout (ignores burst & uses 50/50 doublets)."""
import numpy as np
from scipy.special import logsumexp

EPS = 0.009


def _obs_p(e, amb, rho):
    p_pre = (1.0 - rho) * e + rho * amb
    return np.clip(EPS + (1.0 - 2.0 * EPS) * p_pre, 1e-12, 1.0 - 1e-12)


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    l = len(freq)
    m = len(alt)
    t_pos = np.maximum(total, 0.0)
    c_pos = np.clip(count, 0.0, t_pos)

    # Proper Bayesian diploid posterior P(g | count, total)
    e_g = np.stack([np.zeros(l), het, np.ones(l)], axis=0)  # (3, L)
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

    # Competent classical readout: uses rho+0.04 and het, but independent Binomial (no burst) & 50/50 doublets
    rho_r = rho + 0.04
    e_hat = post_g[:, 1, :] * het[None, :] + post_g[:, 2, :]
    p_s = _obs_p(e_hat, ambient[None, :], rho_r)  # (K, L)

    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    n_pairs = len(pairs)
    pa = np.array([x[0] for x in pairs])
    pb = np.array([x[1] for x in pairs])
    p_d = 0.5 * (p_s[pa] + p_s[pb])

    a_f = alt.astype(np.float64)
    r_f = ref.astype(np.float64)
    ll_s = a_f @ np.log(p_s).T + r_f @ np.log(1.0 - p_s).T + (np.log(max(1.0 - prior, 1e-12)) - np.log(k))
    ll_d = a_f @ np.log(p_d).T + r_f @ np.log(1.0 - p_d).T + (np.log(max(prior, 1e-12)) - np.log(n_pairs))

    ll_all = np.concatenate([ll_s, ll_d], axis=1)
    ll_all -= logsumexp(ll_all, axis=1, keepdims=True)
    probs = np.exp(ll_all)
    probs /= probs.sum(axis=1, keepdims=True)
    return dosage, probs
