"""Control 3 (decoupled/static/naive): PCA + k-means++, reliability=1, lock=0."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, l = alt.shape
    tot = alt.astype(np.float64) + ref.astype(np.float64)
    # Naive centered allele ratio with zero imputation for missing entries
    ratio = np.where(tot > 0, alt.astype(np.float64) / np.maximum(tot, 1.0) - freq[None, :], 0.0)
    n_comp = min(max(k + 2, 16), n - 1, l - 1)
    emb = TruncatedSVD(n_components=n_comp, random_state=0).fit_transform(ratio)
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(emb)
    labels = km.labels_
    start = np.zeros((k, l), dtype=np.float64)
    for c in range(k):
        mask = (labels == c)
        a_sum = alt[mask].sum(axis=0).astype(np.float64)
        t_sum = tot[mask].sum(axis=0).astype(np.float64)
        start[c] = (a_sum + freq) / (t_sum + 1.0)
    start = np.clip(start, 0.001, 0.999)
    # Static decoupled: reliability=1 for all droplets, lock=0 for all clusters
    return start, np.ones(n, dtype=np.float64), np.zeros(k, dtype=np.float64)
