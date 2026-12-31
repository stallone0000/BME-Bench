import numpy as np
from scipy.spatial.distance import cdist


def norm(x):
    return np.linalg.norm(x)


def losses(sample, x, h):
    y, K, pos, _, _ = sample

    # Compare the spatial distribution of power in successive 40 ms windows.
    def power(z):
        p = (z * z).reshape(len(pos), -1, 20).sum(2)
        return p / max(p.sum(), 1e-30)

    D = power(x) - power(h)
    kernel = np.exp(-(cdist(pos, pos) ** 2) / (2 * 24**2))
    loc = np.sqrt(max(0.0, (D * (kernel @ D)).sum()))
    quiet = norm_rows(x) < 0.09 * norm_rows(x).max()
    return np.array(
        [
            norm(x - h) / norm(x),
            norm(np.diff(x - h)) / norm(np.diff(x)),
            norm(h[quiet]) / norm(x),
            norm(K @ (x - h)) / norm(K @ x),
            loc,
        ]
    )


def norm_rows(x):
    return np.linalg.norm(x, axis=1)
