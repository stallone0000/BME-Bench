import numpy as np


def reconstruct(scan):
    N = scan["xyz"].shape[0]
    B = int(np.max(scan["branch"])) + 1
    K = scan["knots"].shape[0]
    F = scan["image"].shape[0]
    return (
        np.zeros((N, K), dtype=np.float64),
        np.ones((B,), dtype=np.float64),
        np.zeros((F, 2), dtype=np.float64),
    )
