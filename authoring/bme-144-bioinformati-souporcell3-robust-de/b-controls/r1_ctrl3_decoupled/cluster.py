"""Control 3 (decoupled/naive): basic k-means discovery without lock/doublets, binomial readout ignoring ASE/burst/+0.04."""
import numpy as np
from scipy.special import logsumexp


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, l = alt.shape
    d = (alt + ref).astype(np.float64)
    cov = d > 0
    # Center imputed ALT fraction by freq
    af = np.where(cov, alt / np.maximum(d, 1.0) - freq[None, :], 0.0)
    # Simple SVD + deterministic farthest-point k-means (no doublet downweight, no lock)
    u, s, _ = np.linalg.svd(af, full_matrices=False)
    emb = u[:, :min(k + 4, u.shape[1])] * s[:min(k + 4, u.shape[1])]
    # Deterministic k-means++
    rng = np.random.default_rng(123)
    centers = np.empty((k, emb.shape[1]))
    centers[0] = emb[0]
    for c in range(1, k):
        dist2 = np.min(np.sum((emb[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
        centers[c] = emb[int(np.argmax(dist2))]
    for _ in range(10):
        labels = np.argmin(np.sum((emb[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        for c in range(k):
            mk = labels == c
            if mk.any():
                centers[c] = emb[mk].mean(axis=0)
    start = np.empty((k, l), dtype=np.float64)
    for c in range(k):
        mk = labels == c
        if mk.any():
            num = alt[mk].sum(axis=0) + 1.0 * freq
            den = d[mk].sum(axis=0) + 1.0
            start[c] = np.clip(num / den, 0.01, 0.99)
        else:
            start[c] = np.clip(freq, 0.01, 0.99)
    return start, np.ones(n, dtype=np.float64), np.zeros(k, dtype=np.float64)


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    # Decoupled binomial EM: ignores burst, ignores 2-state ASE (uses 0.5), ignores +0.04 shift
    m, l = alt.shape
    w = l // 2
    d = (alt + ref).astype(np.float64)
    alt_f = alt.astype(np.float64)
    ref_f = ref.astype(np.float64)

    log_pg0 = np.stack([
        2.0 * np.log(1.0 - freq),
        np.log(2.0 * freq * (1.0 - freq)),
        2.0 * np.log(freq),
    ], axis=-1)
    x3 = np.stack([np.zeros(l), np.full(l, 0.5), np.ones(l)], axis=-1)
    p3 = 0.009 + 0.982 * ((1.0 - rho) * x3 + rho * ambient[:, None])
    lp3 = np.log(p3)
    lq3 = np.log(1.0 - p3)

    c_l = count[:, :w]
    r_l = np.maximum(total[:, :w] - c_l, 0.0)
    log_post = np.broadcast_to(log_pg0[None, :, :], (k, l, 3)).copy()
    log_post[:, :w, :] += c_l[:, :, None] * lp3[None, :w, :] + r_l[:, :, None] * lq3[None, :w, :]
    post = np.exp(log_post - logsumexp(log_post, axis=2, keepdims=True))

    tri_a, tri_b = np.triu_indices(k, k=1)
    n_pairs = len(tri_a)
    for _ in range(3):
        dos = 0.5 * post[:, :, 1] + post[:, :, 2]
        p_s = np.clip(0.009 + 0.982 * ((1.0 - rho) * dos + rho * ambient[None, :]), 1e-4, 1.0 - 1e-4)
        ll_s = alt_f @ np.log(p_s).T + ref_f @ np.log(1.0 - p_s).T
        # Simple 50/50 plug-in doublets
        dos_d = minor * dos[tri_a] + (1.0 - minor) * dos[tri_b]
        p_d1 = np.clip(0.009 + 0.982 * ((1.0 - rho) * dos_d + rho * ambient[None, :]), 1e-4, 1.0 - 1e-4)
        dos_d2 = (1.0 - minor) * dos[tri_a] + minor * dos[tri_b]
        p_d2 = np.clip(0.009 + 0.982 * ((1.0 - rho) * dos_d2 + rho * ambient[None, :]), 1e-4, 1.0 - 1e-4)
        ll_d1 = alt_f @ np.log(p_d1).T + ref_f @ np.log(1.0 - p_d1).T
        ll_d2 = alt_f @ np.log(p_d2).T + ref_f @ np.log(1.0 - p_d2).T
        ll_d = np.logaddexp(ll_d1, ll_d2) - np.log(2.0)

        ll_all = np.hstack([ll_s + np.log((1.0 - prior) / k), ll_d + np.log(prior / n_pairs)])
        prob = np.exp(ll_all - logsumexp(ll_all, axis=1, keepdims=True))
        resp = prob[:, :k].T
        ac = resp @ alt_f
        rc = resp @ ref_f
        log_post = np.broadcast_to(log_pg0[None, :, :], (k, l, 3)).copy()
        log_post[:, :w, :] += c_l[:, :, None] * lp3[None, :w, :] + r_l[:, :, None] * lq3[None, :w, :]
        log_post += ac[:, :, None] * lp3[None, :, :] + rc[:, :, None] * lq3[None, :, :]
        post = np.exp(log_post - logsumexp(log_post, axis=2, keepdims=True))

    dosage = np.clip(0.5 * post[:, :, 1] + post[:, :, 2], 0.0, 1.0)
    prob = np.clip(prob, 0.0, 1.0)
    prob /= prob.sum(axis=1, keepdims=True)
    return dosage, prob
