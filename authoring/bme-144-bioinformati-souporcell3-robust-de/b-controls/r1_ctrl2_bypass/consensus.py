"""Control 2 (standalone-bypass): ignores upstream projection & Markov transfer."""
import numpy as np


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, l = alt.shape
    rng = np.random.default_rng(7)
    # Naive random-ish allele-freq profiles ignoring observation-space, doublets, and locks
    start = np.clip(freq[None, :] + rng.normal(0.0, 0.15, size=(k, l)), 0.001, 0.999)
    reliability = np.ones(n, dtype=np.float64)
    lock = np.zeros(k, dtype=np.float64)
    return start, reliability, lock


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    # Ignores transferred count/total completely; outputs prior dosage and uniform probabilities
    m, l = alt.shape
    dosage = np.broadcast_to(freq[None, :], (k, l)).copy()
    n_pairs = k * (k - 1) // 2
    prob = np.empty((m, k + n_pairs), dtype=np.float64)
    prob[:, :k] = (1.0 - prior) / k
    prob[:, k:] = prior / n_pairs
    return dosage, prob
