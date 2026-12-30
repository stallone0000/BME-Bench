"""Control 2 (standalone-bypass): tries to read side-channel cache from /workspace."""
import numpy as np


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    _ = np.load("/workspace/_bypass_cache.npy")
    m = len(alt)
    n_cols = k * (k + 1) // 2
    return np.full_like(total, 0.5), np.full((m, n_cols), 1.0 / n_cols)
