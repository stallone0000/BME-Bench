"""Wrong Control 3: Clean weighted SVD + exact gauge/calibration, missing boundary conservation."""
import numpy as np


def _weights(ns):
    a, b = ns
    coords = [(i / a, j / b) for i in range(a + 1) for j in range(b + 1) if not ((i == 0 and j == 0) or (i == a and j == b))]
    x = np.array([p[0] for p in coords]); y = np.array([p[1] for p in coords])
    cD = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.9, 0.25), (0.25, 0.9)]
    cE = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (1.0, 0.0), (0.0, 1.0)]
    D = np.array([np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in cD])
    E = np.array([np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in cE])
    return D, E


def _calibrate(T, U, V, D, E):
    d, r = U.shape
    C = np.zeros((5, r, r), dtype=np.float64)
    L = np.zeros((4, d, r), dtype=np.float64)
    R = np.zeros((4, d, r), dtype=np.float64)
    for c in range(5):
        Uw = D[c][:, None] * U; Vw = E[c][:, None] * V
        Tw = D[c][:, None] * T[c] * E[c][None, :]
        Gu_inv_UwT = np.linalg.solve(Uw.T @ Uw, Uw.T)
        Gv_inv_VwT = np.linalg.solve(Vw.T @ Vw, Vw.T)
        C[c] = Gu_inv_UwT @ Tw @ Gv_inv_VwT.T
        if c > 0:
            twv = Tw @ Gv_inv_VwT.T
            L[c - 1] = (twv - Uw @ (Gu_inv_UwT @ twv)) / D[c][:, None]
            twu = Tw.T @ Gu_inv_UwT.T
            R[c - 1] = (twu - Vw @ (Gv_inv_VwT @ twu)) / E[c][:, None]
    return C, L, R


def pack(transfer, branch, ns, rank):
    D, E = _weights(ns)
    Tw = D[0][:, None] * transfer[0] * E[0][None, :]
    u, _, vt = np.linalg.svd(Tw, full_matrices=False)
    U, _ = np.linalg.qr(u[:, :rank] / D[0][:, None])
    V, _ = np.linalg.qr(vt[:rank].T / E[0][:, None])
    C, L, R = _calibrate(transfer, U, V, D, E)
    return U, V, C, L, R
