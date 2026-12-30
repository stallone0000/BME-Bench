"""Control 2: Standalone bypass ignoring inherited projection counts."""
import numpy as np


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    # Ignores count/total from the compiled Rust projection; clusters readout rows standalone.
    m, l = alt.shape
    d = (alt + ref).astype(np.float64)
    frac = np.where(d > 0, alt / np.maximum(d, 1.0), freq[None, :])
    rng = np.random.default_rng(11)
    centers = frac[rng.choice(m, size=k, replace=False)].copy()
    for _ in range(8):
        dist = np.sum((frac[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lbl = dist.argmin(axis=1)
        for h in range(k):
            mask = lbl == h
            if mask.any():
                centers[h] = frac[mask].mean(axis=0)
    dist = np.sum((frac[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    w = np.exp(-0.5 * (dist - dist.min(axis=1, keepdims=True)))
    w /= w.sum(axis=1, keepdims=True)
    n_pairs = k * (k - 1) // 2
    prob = np.hstack([(1.0 - prior) * w, np.full((m, n_pairs), prior / n_pairs)])
    prob /= prob.sum(axis=1, keepdims=True)
    dosage = np.clip(centers, 0.0, 1.0)
    return dosage, prob
