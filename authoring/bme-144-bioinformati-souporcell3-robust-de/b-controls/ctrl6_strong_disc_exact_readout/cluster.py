"""Control 4 (strong-competent-baseline): masked SVD + k-means++ + Binomial EM + doublet downweight + size locks."""
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

EPS = 0.009


def _obs_p(e, amb, rho):
    p_pre = (1.0 - rho) * e + rho * amb
    return np.clip(EPS + (1.0 - 2.0 * EPS) * p_pre, 1e-5, 1.0 - 1e-5)


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, l = alt.shape
    a_f = alt.astype(np.float64)
    r_f = ref.astype(np.float64)
    tot = a_f + r_f
    cov = tot > 0

    # Variance-standardized residual matrix (missing = 0)
    mu = _obs_p(freq, ambient, rho)
    sd = np.sqrt(np.maximum(mu * (1.0 - mu), 0.05))
    z = np.where(cov, (a_f / np.maximum(tot, 1.0) - mu[None, :]) / sd[None, :], 0.0)
    n_comp = min(max(k, 20), n - 1, l - 1)
    emb = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(z)
    # Row normalize embedding to mitigate depth/missingness scale
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)

    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(emb)
    labels = km.labels_

    # Initialize cluster observation probabilities
    centers = np.zeros((k, l), dtype=np.float64)
    for c in range(k):
        m = (labels == c)
        centers[c] = (a_f[m].sum(axis=0) + 1.0 * mu) / (tot[m].sum(axis=0) + 1.0)
    centers = np.clip(centers, 0.005, 0.995)

    # 12 iterations of Binomial EM with uniform weights then doublet-downweighted EM
    weights = np.ones(n, dtype=np.float64)
    for it in range(12):
        log_p = np.log(centers)
        log_q = np.log(1.0 - centers)
        ll = a_f @ log_p.T + r_f @ log_q.T  # (N, K)
        ll_norm = ll - logsumexp(ll, axis=1, keepdims=True)
        resp = np.exp(ll_norm)

        if it == 6 and rate > 0.0:
            # Estimate doublet likelihood comparing best singlet vs best 50/50 top-2 pair
            top2 = np.argpartition(ll, -2, axis=1)[:, -2:]
            c1 = top2[:, 0]
            c2 = top2[:, 1]
            # Vectorized log-likelihood of 50/50 mixture of top-2 donors
            p_mix = 0.5 * (centers[c1] + centers[c2])
            ll_dub = np.sum(a_f * np.log(p_mix) + r_f * np.log(1.0 - p_mix), axis=1)
            ll_best = np.max(ll, axis=1)
            delta = ll_dub - ll_best  # > 0 favors doublet
            # Soft reliability using nominal rate prior
            logit_prior = np.log(max(rate, 1e-6) / max(1.0 - rate, 1e-6))
            p_dub = 1.0 / (1.0 + np.exp(-np.clip(delta + logit_prior, -30, 30)))
            weights = np.clip(1.0 - p_dub, 0.0, 1.0)

        w_resp = resp * weights[:, None]
        num = w_resp.T @ a_f + 0.5 * mu[None, :]
        den = w_resp.T @ tot + 0.5
        centers = np.clip(num / np.maximum(den, 1e-6), 0.005, 0.995)

    # Lock the floor(K/2) smallest clusters to protect rare donors in engine.rs
    sizes = (resp * weights[:, None]).sum(axis=0)
    order = np.argsort(sizes)
    lock = np.zeros(k, dtype=np.float64)
    lock[order[: k // 2]] = 1.0

    start = np.clip(centers, 0.001, 0.999)
    return start, np.clip(weights, 0.0, 1.0), lock
