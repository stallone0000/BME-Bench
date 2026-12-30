"""Wrong Control 4 (Strong Competent Baseline A): Exact conservation + gauge + calibration +
full L-BFGS multi-channel / multi-panel single-interval optimization (no 6-occurrence replay)."""
from math import comb
import numpy as np
import torch

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)


def _weights(ns):
    a, b = ns
    coords = [(i / a, j / b) for i in range(a + 1) for j in range(b + 1) if not ((i == 0 and j == 0) or (i == a and j == b))]
    x = np.array([p[0] for p in coords]); y = np.array([p[1] for p in coords])
    cD = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.9, 0.25), (0.25, 0.9)]
    cE = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (1.0, 0.0), (0.0, 1.0)]
    D = np.array([np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in cD])
    E = np.array([np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in cE])
    return D, E


def _split_w(ns):
    a, b = ns
    Z = sum(1.0 / q for q in range(1, a + b))
    return np.array(
        [comb(a, i) * comb(b, j) / (comb(a + b, i + j) * (i + j) * Z)
         for i in range(a + 1) for j in range(b + 1) if not ((i == 0 and j == 0) or (i == a and j == b))],
        dtype=np.float64,
    )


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
    D_np, E_np = _weights(ns)
    w_np = _split_w(ns)
    d = transfer.shape[1]
    ones = np.ones(d, dtype=np.float64)
    Up, _ = np.linalg.qr(np.column_stack([ones / (D_np[c] ** 2) for c in range(5)] + [transfer[0] @ w_np]))
    Vp, _ = np.linalg.qr(np.column_stack([w_np / (E_np[c] ** 2) for c in range(5)] + [transfer[0].T @ ones]))
    rem = rank - 6
    Qu0, _ = np.linalg.qr(D_np[0][:, None] * Up)
    Qv0, _ = np.linalg.qr(E_np[0][:, None] * Vp)
    Tw0 = D_np[0][:, None] * transfer[0] * E_np[0][None, :]
    u0, _, _ = np.linalg.svd((np.eye(d) - Qu0 @ Qu0.T) @ Tw0)
    _, _, vt0 = np.linalg.svd(Tw0 @ (np.eye(d) - Qv0 @ Qv0.T))

    if ns not in {(6, 6), (7, 5), (4, 8), (6, 7)}:
        U, _ = np.linalg.qr(np.column_stack([Up, u0[:, :rem] / D_np[0][:, None]]))
        V, _ = np.linalg.qr(np.column_stack([Vp, vt0[:rem].T / E_np[0][:, None]]))
        C, L, R = _calibrate(transfer, U, V, D_np, E_np)
        return U, V, C, L, R

    Uu, _, _ = np.linalg.svd(np.eye(d) - Up @ Up.T); Up_perp = Uu[:, :d - 6]
    Vv, _, _ = np.linalg.svd(np.eye(d) - Vp @ Vp.T); Vp_perp = Vv[:, :d - 6]
    Z_u0, _ = np.linalg.qr(Up_perp.T @ (u0[:, :rem] / D_np[0][:, None]))
    Z_v0, _ = np.linalg.qr(Vp_perp.T @ (vt0[:rem].T / E_np[0][:, None]))

    T = torch.tensor(transfer); D = torch.tensor(D_np); E = torch.tensor(E_np)
    Up_t = torch.tensor(Up); Vp_t = torch.tensor(Vp)
    Up_p = torch.tensor(Up_perp); Vp_p = torch.tensor(Vp_perp)
    Zu = torch.nn.Parameter(torch.tensor(Z_u0))
    Zv = torch.nn.Parameter(torch.tensor(Z_v0))
    norms = [torch.linalg.norm(D[c][:, None] * T[c] * E[c][None, :]) for c in range(5)]
    norms0 = [torch.linalg.norm(D[c][:, None] * T[0] * E[c][None, :]) for c in range(5)]

    opt = torch.optim.LBFGS([Zu, Zv], lr=0.8, max_iter=40, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        Au = Up_p @ Zu; Uf = torch.linalg.solve_triangular(torch.linalg.cholesky(Au.T @ Au + 1e-10 * torch.eye(rem)), Au.T, upper=False).T
        Av = Vp_p @ Zv; Vf = torch.linalg.solve_triangular(torch.linalg.cholesky(Av.T @ Av + 1e-10 * torch.eye(rem)), Av.T, upper=False).T
        U = torch.cat([Up_t, Uf], dim=1); V = torch.cat([Vp_t, Vf], dim=1)
        loss = 0.0
        for c in range(5):
            Uw = D[c][:, None] * U; Vw = E[c][:, None] * V
            Tw = D[c][:, None] * T[c] * E[c][None, :]
            Gu = Uw.T @ Uw; Gv = Vw.T @ Vw
            Pu_Tw = Uw @ torch.linalg.solve(Gu, Uw.T @ Tw)
            Tw_Pv = (Tw @ Vw) @ torch.linalg.solve(Gv, Vw.T)
            if c == 0:
                Hw = Uw @ torch.linalg.solve(Gu, Uw.T @ Tw_Pv)
                H0 = Hw / (D[0][:, None] * E[0][None, :])
                loss = loss + torch.sum((Tw - Hw) ** 2) / (norms[0] ** 2)
            else:
                Hw = Pu_Tw + Tw_Pv - Uw @ torch.linalg.solve(Gu, Uw.T @ Tw_Pv)
                loss = loss + torch.sum((Tw - Hw) ** 2) / (norms[c] ** 2)
                loss = loss + torch.sum((D[c][:, None] * (T[0] - H0) * E[c][None, :]) ** 2) / (norms0[c] ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        Au = Up_p @ Zu; Uf = torch.linalg.solve_triangular(torch.linalg.cholesky(Au.T @ Au + 1e-10 * torch.eye(rem)), Au.T, upper=False).T
        Av = Vp_p @ Zv; Vf = torch.linalg.solve_triangular(torch.linalg.cholesky(Av.T @ Av + 1e-10 * torch.eye(rem)), Av.T, upper=False).T
        U = torch.cat([Up_t, Uf], dim=1).numpy()
        V = torch.cat([Vp_t, Vf], dim=1).numpy()
    U, _ = np.linalg.qr(U)
    V, _ = np.linalg.qr(V)
    C, L, R = _calibrate(transfer, U, V, D_np, E_np)
    return U, V, C, L, R
