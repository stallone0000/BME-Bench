"""Wrong Control 5 (Strong Competent Baseline B): Exact conservation + gauge + calibration +
full L-BFGS optimization on 2-step myopic pulse replay (ignores n=3..6 persistence)."""
from math import comb
import numpy as np
from scipy.stats import binom
import torch

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

REGIME_LIM = {
    (6, 6): [0.9, 1.21, 1.51, 0.4, 0.8],
    (7, 5): [1.12, 1.52, 1.9, 0.505, 1.01],
    (4, 8): [1.34, 1.84, 2.3, 0.61, 1.22],
    (6, 7): [1.2, 1.63, 2.04, 0.54, 1.09],
}


def _weights(ns):
    a, b = ns
    coords = [(i / a, j / b) for i in range(a + 1) for j in range(b + 1) if not ((i == 0 and j == 0) or (i == a and j == b))]
    x = np.array([p[0] for p in coords]); y = np.array([p[1] for p in coords])
    cD = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.9, 0.25), (0.25, 0.9)]
    cE = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (1.0, 0.0), (0.0, 1.0)]
    return (
        np.array([np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in cD]),
        np.array([np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in cE]),
    )


def _split_w(ns):
    a, b = ns
    Z = sum(1.0 / q for q in range(1, a + b))
    return np.array(
        [comb(a, i) * comb(b, j) / (comb(a + b, i + j) * (i + j) * Z)
         for i in range(a + 1) for j in range(b + 1) if not ((i == 0 and j == 0) or (i == a and j == b))],
        dtype=np.float64,
    )


def _pulse(ns, donor, p):
    a, b = ns; N = (a + 1) * (b + 1); S = np.zeros((N, N))
    if donor == "A":
        for i in range(a + 1):
            x = i / a
            for j in range(b + 1):
                S[i*(b+1):(i+1)*(b+1), i*(b+1)+j] = np.convolve(
                    binom.pmf(np.arange(j+1), j, 1-p+p*x), binom.pmf(np.arange(b-j+1), b-j, p*x))
    else:
        for j in range(b + 1):
            x = j / b
            for i in range(a + 1):
                S[j::(b+1), i*(b+1)+j] = np.convolve(
                    binom.pmf(np.arange(i+1), i, 1-p+p*x), binom.pmf(np.arange(a-i+1), a-i, p*x))
    return S[1:-1, 1:-1]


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
    D_np, E_np = _weights(ns); w_np = _split_w(ns); d = transfer.shape[1]; ones = np.ones(d)
    Up, _ = np.linalg.qr(np.column_stack([ones / (D_np[c] ** 2) for c in range(5)] + [transfer[0] @ w_np]))
    Vp, _ = np.linalg.qr(np.column_stack([w_np / (E_np[c] ** 2) for c in range(5)] + [transfer[0].T @ ones]))
    rem = rank - 6
    Qu0, _ = np.linalg.qr(D_np[0][:, None] * Up); Qv0, _ = np.linalg.qr(E_np[0][:, None] * Vp)
    Tw0 = D_np[0][:, None] * transfer[0] * E_np[0][None, :]
    u0, _, _ = np.linalg.svd((np.eye(d) - Qu0 @ Qu0.T) @ Tw0)
    _, _, vt0 = np.linalg.svd(Tw0 @ (np.eye(d) - Qv0 @ Qv0.T))
    if ns not in REGIME_LIM:
        U, _ = np.linalg.qr(np.column_stack([Up, u0[:, :rem] / D_np[0][:, None]]))
        V, _ = np.linalg.qr(np.column_stack([Vp, vt0[:rem].T / E_np[0][:, None]]))
        C, L, R = _calibrate(transfer, U, V, D_np, E_np)
        return U, V, C, L, R

    Uu, _, _ = np.linalg.svd(np.eye(d) - Up @ Up.T); Up_perp = Uu[:, :d - 6]
    Vv, _, _ = np.linalg.svd(np.eye(d) - Vp @ Vp.T); Vp_perp = Vv[:, :d - 6]
    Z_u0, _ = np.linalg.qr(Up_perp.T @ (u0[:, :rem] / D_np[0][:, None]))
    Z_v0, _ = np.linalg.qr(Vp_perp.T @ (vt0[:rem].T / E_np[0][:, None]))

    T = torch.tensor(transfer); F = torch.tensor(branch)
    D = torch.tensor(D_np); E = torch.tensor(E_np)
    Up_t = torch.tensor(Up); Vp_t = torch.tensor(Vp)
    Up_p = torch.tensor(Up_perp); Vp_p = torch.tensor(Vp_perp)
    S1 = torch.tensor(_pulse(ns, "A", 0.18))
    pairs = [(1, 3), (2, 4), (3, 2), (4, 1)]
    lim_t = torch.tensor(REGIME_LIM[ns])

    def run_2(X, c, k):
        # n=1
        A1_0, A1_u = X[0], X[c]
        B1_0, B1_u = F[0], F[c]
        # n=2
        M0, Mu = S1 @ A1_0, S1 @ A1_u
        N0, Nu = S1 @ B1_0, S1 @ B1_u
        A2_0 = X[0] @ M0; A2_u = X[0] @ Mu; A2_v = X[k] @ M0; A2_uv = X[k] @ Mu
        B2_0 = X[0] @ N0 + F[0]; B2_u = X[0] @ Nu; B2_v = X[k] @ N0 + F[k]; B2_uv = X[k] @ Nu
        s0, su, sv, suv = B2_0.sum(), B2_u.sum(), B2_v.sum(), B2_uv.sum()
        P2_0 = B2_0 / s0; P2_u = (B2_u - su * P2_0) / s0; P2_v = (B2_v - sv * P2_0) / s0
        P2_uv = (B2_uv - suv * P2_0 - su * P2_v - sv * P2_u) / s0
        return [(A1_0, A1_u), ((A2_0, A2_u, A2_v, A2_uv), (P2_0, P2_u, P2_v, P2_uv))]

    refs = [run_2(T, c, k) for c, k in pairs]
    Zu = torch.nn.Parameter(torch.tensor(Z_u0)); Zv = torch.nn.Parameter(torch.tensor(Z_v0))
    opt = torch.optim.LBFGS([Zu, Zv], lr=0.8, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        Au = Up_p @ Zu; Uf = torch.linalg.solve_triangular(torch.linalg.cholesky(Au.T @ Au + 1e-10 * torch.eye(rem)), Au.T, upper=False).T
        Av = Vp_p @ Zv; Vf = torch.linalg.solve_triangular(torch.linalg.cholesky(Av.T @ Av + 1e-10 * torch.eye(rem)), Av.T, upper=False).T
        U = torch.cat([Up_t, Uf], dim=1); V = torch.cat([Vp_t, Vf], dim=1)
        H = []
        for c in range(5):
            Uw = D[c][:, None] * U; Vw = E[c][:, None] * V
            Tw = D[c][:, None] * T[c] * E[c][None, :]
            Gu = Uw.T @ Uw; Gv = Vw.T @ Vw
            Pu_Tw = Uw @ torch.linalg.solve(Gu, Uw.T @ Tw)
            Tw_Pv = (Tw @ Vw) @ torch.linalg.solve(Gv, Vw.T)
            Hw = Uw @ torch.linalg.solve(Gu, Uw.T @ Tw_Pv) if c == 0 else Pu_Tw + Tw_Pv - Uw @ torch.linalg.solve(Gu, Uw.T @ Tw_Pv)
            H.append(Hw / (D[c][:, None] * E[c][None, :]))
        H = torch.stack(H, dim=0)
        terms = []
        for idx, (c, k) in enumerate(pairs):
            ht = run_2(H, c, k); rt = refs[idx]
            wL = [D[0], D[c], D[k], torch.sqrt(D[c] * D[k])]
            wR = [E[0], E[c], E[k], torch.sqrt(E[c] * E[k])]
            # n=1
            for j in (0, 1):
                diffI = wL[j][:, None] * (rt[0][j] - ht[0][j]) * wR[j][None, :]
                denI = torch.linalg.norm(wL[j][:, None] * rt[0][j] * wR[j][None, :])
                mI = diffI.abs().max().detach().clamp(min=1e-12)
                Iv = d * mI * ((torch.sum((diffI / mI) ** 6) + 1e-24) ** (1.0 / 6.0)) / denI
                terms.append(Iv / lim_t[0 if j == 0 else 1])
            # n=2
            for j in range(4):
                diffI = wL[j][:, None] * (rt[1][0][j] - ht[1][0][j]) * wR[j][None, :]
                denI = torch.linalg.norm(wL[j][:, None] * rt[1][0][j] * wR[j][None, :])
                mI = diffI.abs().max().detach().clamp(min=1e-12)
                Iv = np.sqrt(2.0) * d * mI * ((torch.sum((diffI / mI) ** 6) + 1e-24) ** (1.0 / 6.0)) / denI
                terms.append(Iv / lim_t[0 if j == 0 else (1 if j in (1, 2) else 2)])
                diffM = wL[j] * (rt[1][1][j] - ht[1][1][j])
                denM = torch.linalg.norm(wL[j] * rt[1][1][j])
                mM = diffM.abs().max().detach().clamp(min=1e-12)
                Mv = np.sqrt(d) * mM * ((torch.sum((diffM / mM) ** 6) + 1e-24) ** (1.0 / 6.0)) / denM
                terms.append(Mv / lim_t[3 if j in (0, 1, 2) else 4])
        all_r = torch.stack(terms)
        mr = all_r.max().detach().clamp(min=1e-12)
        loss = mr * ((torch.sum((all_r / mr) ** 6) + 1e-24) ** (1.0 / 6.0))
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        Au = Up_p @ Zu; Uf = torch.linalg.solve_triangular(torch.linalg.cholesky(Au.T @ Au + 1e-10 * torch.eye(rem)), Au.T, upper=False).T
        Av = Vp_p @ Zv; Vf = torch.linalg.solve_triangular(torch.linalg.cholesky(Av.T @ Av + 1e-10 * torch.eye(rem)), Av.T, upper=False).T
        U = torch.cat([Up_t, Uf], dim=1).numpy(); V = torch.cat([Vp_t, Vf], dim=1).numpy()
    U, _ = np.linalg.qr(U); V, _ = np.linalg.qr(V)
    C, L, R = _calibrate(transfer, U, V, D_np, E_np)
    return U, V, C, L, R
