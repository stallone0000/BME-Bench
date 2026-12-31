import numpy as np


def reconstruct(scan):
    N = scan["xyz"].shape[0]
    B = int(scan["branch"].max()) + 1
    F = scan["camera"].shape[0]
    K = scan["knots"].shape[0]
    return (
        np.full((N, K), 0.1, dtype=np.float64),
        np.ones(B, dtype=np.float64),
        np.zeros((F, 2), dtype=np.float64),
    )
