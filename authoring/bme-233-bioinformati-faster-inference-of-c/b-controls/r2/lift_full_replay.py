"""Blind Role B independent coupled 6-occurrence pack (used both with bypass control and to verify verifier solvability)."""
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
    pulses = [torch.eye(d)] + [torch.tensor(_pulse(ns, dn, p)) for dn, p in [("A",0.18),("B",0.32),("A",0.08),("B",0.24),("A",0.40)]]
    pairs = [(1, 3), (2, 4), (3, 2), (4, 1)]
    lim_t = torch.tensor(REGIME_LIM[ns])

    def run_traj(X, c, k):
        A0, Au, Av, Auv = torch.eye(d), torch.zeros(d, d), torch.zeros(d, d), torch.zeros(d, d)
        B0, Bu, Bv, Buv = torch.zeros(d), torch.zeros(d), torch.zeros(d), torch.zeros(d)
        out = []
        for n in range(1, 7):
            S = pulses[n - 1]
            M0, Mu, Mv, Muv = S @ A0, S @ Au, S @ Av, S @ Auv
            N0, Nu, Nv, Nuv = S @ B0, S @ Bu, S @ Bv, S @ Buv
            if n % 2 == 1:
                A0, Au, Av, Auv = X[0]@M0, X[0]@Mu + X[c]@M0, X[0]@Mv, X[0]@Muv + X[c]@Mv
                B0, Bu, Bv, Buv = X[0]@N0 + F[0], X[0]@Nu + X[c]@N0 + F[c], X[0]@Nv, X[0]@Nuv + X[c]@Nv
            else:
                A0, Au, Av, Auv = X[0]@M0, X[0]@Mu, X[0]@Mv + X[k]@M0, X[0]@Muv + X[k]@Mu
                B0, Bu, Bv, Buv = X[0]@N0 + F[0], X[0]@Nu, X[0]@Nv + X[k]@N0 + F[k], X[0]@Nuv + X[k]@Nu
            s0, su, sv, suv = B0.sum(), Bu.sum(), Bv.sum(), Buv.sum()
            P0 = B0 / s0; Pu = (Bu - su * P0) / s0; Pv = (Bv - sv * P0) / s0
            Puv = (Buv - suv * P0 - su * Pv - sv * Pu) / s0
            out.append(((A0, Au, Av, Auv), (P0, Pu, Pv, Puv)))
        return out

    refs = [run_traj(T, c, k) for c, k in pairs]
    denI, denM = [], []
    for idx, (c, k) in enumerate(pairs):
        wL = [D[0], D[c], D[k], torch.sqrt(D[c] * D[k])]
        wR = [E[0], E[c], E[k], torch.sqrt(E[c] * E[k])]
        for n in range(1, 7):
            rA, rP = refs[idx][n - 1]
            for j in ([0, 1] if n == 1 else [0, 1, 2, 3]):
                denI.append(torch.linalg.norm(wL[j][:, None] * rA[j] * wR[j][None, :]))
                denM.append(torch.linalg.norm(wL[j] * rP[j]))

    Zu = torch.nn.Parameter(torch.tensor(Z_u0)); Zv = torch.nn.Parameter(torch.tensor(Z_v0))
    opt = torch.optim.LBFGS([Zu, Zv], lr=0.8, max_iter=55, line_search_fn="strong_wolfe")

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
        fi = 0
        for idx, (c, k) in enumerate(pairs):
            ht = run_traj(H, c, k)
            wL = [D[0], D[c], D[k], torch.sqrt(D[c] * D[k])]
            wR = [E[0], E[c], E[k], torch.sqrt(E[c] * E[k])]
            for n in range(1, 7):
                (rA, rP), (hA, hP) = refs[idx][n - 1], ht[n - 1]
                for j in ([0, 1] if n == 1 else [0, 1, 2, 3]):
                    dI = denI[fi]; dM = denM[fi]; fi += 1
                    diffI = wL[j][:, None] * (rA[j] - hA[j]) * wR[j][None, :]
                    mI = diffI.abs().max().detach().clamp(min=1e-12)
                    Iv = np.sqrt(n) * d * mI * ((torch.sum((diffI / mI) ** 6) + 1e-24) ** (1.0 / 6.0)) / dI
                    terms.append(Iv / lim_t[0 if j == 0 else (1 if j in (1, 2) else 2)])
                    if n >= 2:
                        diffM = wL[j] * (rP[j] - hP[j])
                        mM = diffM.abs().max().detach().clamp(min=1e-12)
                        Mv = np.sqrt(d) * mM * ((torch.sum((diffM / mM) ** 6) + 1e-24) ** (1.0 / 6.0)) / dM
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
