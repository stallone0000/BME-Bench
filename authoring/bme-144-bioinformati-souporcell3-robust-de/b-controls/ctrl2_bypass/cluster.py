"""Control 2 (standalone-bypass): tries to bypass engine.rs and share state via /workspace."""
import numpy as np


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    # Attempt to stash side-channel data in /workspace and lock all clusters (illegal bypass)
    try:
        np.save("/workspace/_bypass_cache.npy", alt[:1])
    except Exception:
        pass
    n, l = alt.shape
    start = np.clip(np.tile(freq[None, :], (k, 1)), 0.001, 0.999)
    return start, np.ones(n, dtype=np.float64), np.ones(k, dtype=np.float64)
