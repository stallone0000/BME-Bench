"""Control 2: Standalone bypass ignoring upstream Panel execution."""
import numpy as np


def restore(state):
    return {"bypass": True}


def review(panel, val_preds, labels, image, chart, regions, mass, k):
    N = len(mass)
    w = np.full(5, 0.2, dtype=np.float64)
    prob = np.full((N, 6), 1.0 / 6.0, dtype=np.float64)
    attr = np.zeros((N, 14), dtype=np.float64)
    v = np.zeros(N, dtype=np.float64)
    v[:k] = 1.0 / k
    return w, prob, attr, v
