"""Decoupled/naive control: weighted SVD of T[0] with exact conservation & calibration,
ignoring derivative-channel coupling and 6-horizon admixture-pulse replay."""

import numpy as np
import scipy.linalg as la

CENTERS = [
    ((0.0, 0.0), (0.0, 0.0)),
    ((0.5, 0.0), (0.5, 0.0)),
    ((0.0, 0.5), (0.0, 0.5)),
    ((0.9, 0.25), (1.0, 0.0)),
    ((0.25, 0.9), (0.0, 1.0)),
]


def _weights(a, b):
    xs, ys = [], []
    for i in range(a + 1):
        for j in range(b + 1):
            if (i == 0 and j == 0) or (i == a and j == b):
                continue
            xs.append(i / a)
            ys.append(j / b)
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    D = np.empty((5, len(xs)), dtype=np.float64)
    E = np.empty((5, len(xs)), dtype=np.float64)
    for c, ((sy, ty), (so, to)) in enumerate(CENTERS):
        D[c] = np.sqrt(0.01 + np.exp(-24.0 * ((xs - sy) ** 2 + (ys - ty) ** 2)))
        E[c] = np.sqrt(0.01 + np.exp(-24.0 * ((xs - so) ** 2 + (ys - to) ** 2)))
    return D, E


def _make_basis(fixed_cols, cand_mat, r):
    Qf, _ = la.qr(fixed_cols, mode="economic")
    k = Qf.shape[1]
    rem = cand_mat - Qf @ (Qf.T @ cand_mat)
    Ur, _, _ = la.svd(rem, full_matrices=False)
    U, _ = la.qr(np.hstack([Qf, Ur[:, : r - k]]), mode="economic")
    return U


def _calibrate(U, V, T, D, E):
    d, r = U.shape
    C = np.empty((5, r, r), dtype=np.float64)
    L = np.empty((4, d, r), dtype=np.float64)
    R = np.empty((4, d, r), dtype=np.float64)
    for c in range(5):
        dc, ec = D[c], E[c]
        Qu, Ru = la.qr(dc[:, None] * U, mode="economic")
        Qv, Rv = la.qr(ec[:, None] * V, mode="economic")
        W = (dc[:, None] * T[c]) * ec[None, :]
        M = Qu.T @ W @ Qv
        C[c] = la.solve_triangular(Ru, la.solve_triangular(Rv, M.T, lower=False).T, lower=False)
        if c > 0:
            WL = W @ Qv
            WL -= Qu @ (Qu.T @ WL)
            L[c - 1] = la.solve_triangular(Rv, WL.T, lower=False).T / dc[:, None]
            WR = W.T @ Qu
            WR -= Qv @ (Qv.T @ WR)
            R[c - 1] = la.solve_triangular(Ru, WR.T, lower=False).T / ec[:, None]
    return C, L, R


def pack(transfer, branch, ns, rank):
    D, E = _weights(*ns)
    fixed_U = np.column_stack([1.0 / (D[c] ** 2) for c in range(5)])
    fixed_V = transfer[0].sum(axis=0)[:, None]
    W0 = (D[0][:, None] * transfer[0]) * E[0][None, :]
    u0, s0, vt0 = la.svd(W0, full_matrices=False)
    U = _make_basis(fixed_U, (u0 / D[0][:, None]) * s0[None, :], rank)
    V = _make_basis(fixed_V, (vt0.T / E[0][:, None]) * s0[None, :], rank)
    C, L, R = _calibrate(U, V, transfer, D, E)
    return U, V, C, L, R
