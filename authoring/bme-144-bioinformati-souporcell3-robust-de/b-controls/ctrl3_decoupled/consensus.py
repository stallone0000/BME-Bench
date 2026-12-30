"""Control 3 (decoupled/static/naive): raw empirical dosage, independent Binomial 50/50 readout."""
import numpy as np
from scipy.special import logsumexp


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    l = len(freq)
    m = len(alt)
    # Naive empirical dosage with mild Laplace smoothing toward freq
    t_pos = np.maximum(total, 0.0)
    c_pos = np.clip(count, 0.0, t_pos)
    dosage = np.clip((c_pos + 2.0 * freq[None, :]) / (t_pos + 2.0), 0.0, 1.0)

    # Naive point-estimate independent Binomial readout ignoring burst, minor, rho+0.04, het
    eps = 0.01
    p_s = np.clip(eps + (1.0 - 2.0 * eps) * dosage, 1e-4, 1.0 - 1e-4)  # (K, L)
    log_p_s = np.log(p_s)
    log_q_s = np.log(1.0 - p_s)

    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    n_pairs = len(pairs)
    pa = np.array([x[0] for x in pairs])
    pb = np.array([x[1] for x in pairs])
    p_d = 0.5 * (p_s[pa] + p_s[pb])
    log_p_d = np.log(p_d)
    log_q_d = np.log(1.0 - p_d)

    a_f = alt.astype(np.float64)
    r_f = ref.astype(np.float64)
    ll_s = a_f @ log_p_s.T + r_f @ log_q_s.T + (np.log(max(1.0 - prior, 1e-9)) - np.log(k))
    ll_d = a_f @ log_p_d.T + r_f @ log_q_d.T + (np.log(max(prior, 1e-9)) - np.log(n_pairs))

    ll_all = np.concatenate([ll_s, ll_d], axis=1)
    ll_all -= logsumexp(ll_all, axis=1, keepdims=True)
    probs = np.exp(ll_all)
    probs /= probs.sum(axis=1, keepdims=True)
    return dosage, probs
