"""Strong competent baseline: exact smart conservation, exact weighted calibration & gauge,
and 120-iteration reverse-mode adjoint Riemannian smooth-max descent across all 6 admixture-pulse
horizons, background contrast, and accumulated mutation (without Cholesky-preconditioned L-BFGS-B)."""

import numpy as np
import scipy.linalg as la
from scipy.stats import binom

CENTERS = [
    ((0.0, 0.0), (0.0, 0.0)),
    ((0.5, 0.0), (0.5, 0.0)),
    ((0.0, 0.5), (0.0, 0.5)),
    ((0.9, 0.25), (1.0, 0.0)),
    ((0.25, 0.9), (0.0, 1.0)),
]
PULSES = [("A", 0.18), ("B", 0.32), ("A", 0.08), ("B", 0.24), ("A", 0.40)]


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


def _pulse(a, b, donor, p):
    N = (a + 1) * (b + 1)
    S_full = np.zeros((N, N), dtype=np.float64)
    if donor == "A":
        for i in range(a + 1):
            x = i / a
            p1, p2 = 1.0 - p + p * x, p * x
            for j in range(b + 1):
                pmf = np.convolve(
                    binom.pmf(np.arange(j + 1), j, p1),
                    binom.pmf(np.arange(b - j + 1), b - j, p2),
                )
                S_full[i * (b + 1) + np.arange(b + 1), i * (b + 1) + j] = pmf
    else:
        for j in range(b + 1):
            x = j / b
            p1, p2 = 1.0 - p + p * x, p * x
            for i in range(a + 1):
                pmf = np.convolve(
                    binom.pmf(np.arange(i + 1), i, p1),
                    binom.pmf(np.arange(a - i + 1), a - i, p2),
                )
                S_full[np.arange(a + 1) * (b + 1) + j, i * (b + 1) + j] = pmf
    return S_full[1:-1, 1:-1]


def _decode(U, V, C, L, R):
    d = U.shape[0]
    H = np.empty((5, d, d), dtype=np.float64)
    H[0] = U @ C[0] @ V.T
    for c in range(1, 5):
        H[c] = U @ C[c] @ V.T + L[c - 1] @ V.T + U @ R[c - 1].T
    return H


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


def _make_basis(fixed_cols, cand_mat, r):
    Qf, _ = la.qr(fixed_cols, mode="economic")
    k = Qf.shape[1]
    rem = cand_mat - Qf @ (Qf.T @ cand_mat)
    Ur, _, _ = la.svd(rem, full_matrices=False)
    U, _ = la.qr(np.hstack([Qf, Ur[:, : r - k]]), mode="economic")
    return U


def _make_V_cons(U, V_free_weighted, T, D, r):
    ones = np.ones(T.shape[1])
    v_cons = [T[0].sum(axis=0)]
    for c in range(1, 5):
        dc = D[c]
        Qu, _ = la.qr(dc[:, None] * U, mode="economic")
        v = ones / dc
        u_res = dc * (v - Qu @ (Qu.T @ v))
        v_cons.append(T[c].T @ u_res)
    Qvf, _ = la.qr(np.column_stack(v_cons), mode="economic")
    rem = V_free_weighted - Qvf @ (Qvf.T @ V_free_weighted)
    Vr, _, _ = la.svd(rem, full_matrices=False)
    V, _ = la.qr(np.hstack([Qvf, Vr[:, : r - 5]]), mode="economic")
    return V, Qvf


def _pullback(U, V, T, D, E, g_H):
    g_U, g_V = np.zeros_like(U), np.zeros_like(V)
    for c in range(5):
        dc, ec = D[c], E[c]
        Qu, Ru = la.qr(dc[:, None] * U, mode="economic")
        Qv, Rv = la.qr(ec[:, None] * V, mode="economic")
        W = (dc[:, None] * T[c]) * ec[None, :]
        G = (g_H[c] / dc[:, None]) / ec[None, :]
        if c == 0:
            Mu = (W @ Qv) @ Qv.T
            Mv = Qu @ (Qu.T @ W)
        else:
            Mu = W - (W @ Qv) @ Qv.T
            Mv = W - Qu @ (Qu.T @ W)
        Bu = G @ Mu.T
        Su = (Bu + Bu.T) @ Qu
        Su -= Qu @ (Qu.T @ Su)
        g_U += dc[:, None] * la.solve_triangular(Ru, Su.T, lower=False).T
        Bv = G.T @ Mv
        Sv = (Bv + Bv.T) @ Qv
        Sv -= Qv @ (Qv.T @ Sv)
        g_V += ec[:, None] * la.solve_triangular(Rv, Sv.T, lower=False).T
    return g_U, g_V


def pack(transfer, branch, ns, rank):
    a, b = ns
    T, F = transfer, branch
    d = T.shape[1]
    D, E = _weights(a, b)
    S_list = [_pulse(a, b, donor, p) for donor, p in PULSES]

    A_ref = np.empty((6, 5, d, d))
    B_ref = np.empty((6, 5, d))
    A_ref[0], B_ref[0] = T, F
    for n in range(1, 6):
        S = S_list[n - 1]
        SA0, SB0 = S @ A_ref[n - 1, 0], S @ B_ref[n - 1, 0]
        A_ref[n, 0], B_ref[n, 0] = T[0] @ SA0, T[0] @ SB0 + F[0]
        for c in range(1, 5):
            A_ref[n, c] = T[c] @ SA0 + T[0] @ (S @ A_ref[n - 1, c])
            B_ref[n, c] = T[c] @ SB0 + T[0] @ (S @ B_ref[n - 1, c]) + F[c]

    M_ref = np.zeros((6, 5, d))
    den_inh = np.zeros((6, 5))
    den_bg = np.zeros((6, 5))
    den_mut = np.zeros((6, 5))
    for n in range(6):
        mu = np.mean(B_ref[n, 0])
        dm = B_ref[n, 0] ** 2 + (0.1 * mu) ** 2
        for c in range(5):
            dc, ec = D[c], E[c]
            den_inh[n, c] = la.norm((dc[:, None] * A_ref[n, c]) * ec[None, :], "fro")
            den_mut[n, c] = la.norm(dc * B_ref[n, c])
            if c > 0:
                M_ref[n, c] = B_ref[n, 0] * B_ref[n, c] / dm
                den_bg[n, c] = la.norm(
                    (dc[:, None] * (A_ref[n, c] - M_ref[n, c][:, None] * A_ref[n, 0])) * ec[None, :],
                    "fro",
                )

    def loss_grad(H, beta):
        Ah = np.empty((6, 5, d, d))
        Bh = np.empty((6, 5, d))
        Ah[0], Bh[0] = H, F
        for n in range(1, 6):
            S = S_list[n - 1]
            SA0, SB0 = S @ Ah[n - 1, 0], S @ Bh[n - 1, 0]
            Ah[n, 0], Bh[n, 0] = H[0] @ SA0, H[0] @ SB0 + F[0]
            for c in range(1, 5):
                Ah[n, c] = H[c] @ SA0 + H[0] @ (S @ Ah[n - 1, c])
                Bh[n, c] = H[c] @ SB0 + H[0] @ (S @ Bh[n - 1, c]) + F[c]
        eps = 1e-12
        max_v = 0.0
        inh_r = np.empty((6, 5, d, d))
        bg_r = np.empty((6, 5, d, d))
        mut_r = np.empty((6, 5, d))
        si = np.empty((6, 5))
        sb = np.empty((6, 5))
        sm = np.empty((6, 5))
        for n in range(6):
            sqn = np.sqrt(n + 1.0)
            for c in range(5):
                dc, ec = D[c], E[c]
                si[n, c] = sqn * d / den_inh[n, c]
                ri = si[n, c] * ((dc[:, None] * (Ah[n, c] - A_ref[n, c])) * ec[None, :])
                inh_r[n, c] = ri
                max_v = max(max_v, float(np.max(np.abs(ri))))
                sm[n, c] = 2.0 * np.sqrt(d) / den_mut[n, c]
                rm = sm[n, c] * (dc * (Bh[n, c] - B_ref[n, c]))
                mut_r[n, c] = rm
                max_v = max(max_v, float(np.max(np.abs(rm))))
                if c > 0:
                    sb[n, c] = sqn * d / den_bg[n, c]
                    db = (Ah[n, c] - A_ref[n, c]) - M_ref[n, c][:, None] * (Ah[n, 0] - A_ref[n, 0])
                    rb = sb[n, c] * ((dc[:, None] * db) * ec[None, :])
                    bg_r[n, c] = rb
                    max_v = max(max_v, float(np.max(np.abs(rb))))
        Z = 0.0
        g_Ah = np.zeros_like(Ah)
        g_Bh = np.zeros_like(Bh)
        for n in range(6):
            for c in range(5):
                dc, ec = D[c], E[c]
                ri = inh_r[n, c]
                ai = np.sqrt(ri * ri + eps)
                ei = np.exp(beta * (ai - max_v))
                Z += np.sum(ei)
                g_Ah[n, c] += (dc[:, None] * ((ei * ri / ai) * si[n, c])) * ec[None, :]
                if n > 0:
                    rm = mut_r[n, c]
                    am = np.sqrt(rm * rm + eps)
                    em = np.exp(beta * (am - max_v))
                    Z += np.sum(em)
                    g_Bh[n, c] += dc * ((em * rm / am) * sm[n, c])
                if c > 0:
                    rb = bg_r[n, c]
                    ab = np.sqrt(rb * rb + eps)
                    eb = np.exp(beta * (ab - max_v))
                    Z += np.sum(eb)
                    gb = (dc[:, None] * ((eb * rb / ab) * sb[n, c])) * ec[None, :]
                    g_Ah[n, c] += gb
                    g_Ah[n, 0] -= M_ref[n, c][:, None] * gb
        loss = max_v + np.log(Z) / beta
        g_Ah /= Z
        g_Bh /= Z
        g_H = np.zeros_like(H)
        for n in range(5, 0, -1):
            S = S_list[n - 1]
            SA0, SB0 = S @ Ah[n - 1, 0], S @ Bh[n - 1, 0]
            g_H[0] += g_Ah[n, 0] @ SA0.T + np.outer(g_Bh[n, 0], SB0)
            g_SA0 = H[0].T @ g_Ah[n, 0]
            g_SB0 = H[0].T @ g_Bh[n, 0]
            for c in range(1, 5):
                SAc, SBc = S @ Ah[n - 1, c], S @ Bh[n - 1, c]
                g_H[c] += g_Ah[n, c] @ SA0.T + np.outer(g_Bh[n, c], SB0)
                g_SA0 += H[c].T @ g_Ah[n, c]
                g_SB0 += H[c].T @ g_Bh[n, c]
                g_H[0] += g_Ah[n, c] @ SAc.T + np.outer(g_Bh[n, c], SBc)
                g_Ah[n - 1, c] += S.T @ (H[0].T @ g_Ah[n, c])
                g_Bh[n - 1, c] += S.T @ (H[0].T @ g_Bh[n, c])
            g_Ah[n - 1, 0] += S.T @ g_SA0
            g_Bh[n - 1, 0] += S.T @ g_SB0
        g_H += g_Ah[0]
        return loss, max_v, g_H

    u_fix = 1.0 / (D[0] ** 2)
    u_fix /= la.norm(u_fix)
    u0, s0, vt0 = la.svd(T[0], full_matrices=False)
    U = _make_basis(u_fix[:, None], u0 * s0[None, :], rank)
    V, Qvf = _make_V_cons(U, vt0.T * s0[None, :], T, D, rank)

    best_UV = (U.copy(), V.copy())
    best_max = 1e9
    lr_u, lr_v = 0.25, 0.25
    n_iter = 100
    for it in range(n_iter):
        beta = 15.0 + 45.0 * (it / n_iter)
        C, L, R = _calibrate(U, V, T, D, E)
        loss, mv, g_H = loss_grad(_decode(U, V, C, L, R), beta)
        if mv < best_max:
            best_max = mv
            best_UV = (U.copy(), V.copy())
        _, g_V = _pullback(U, V, T, D, E, g_H)

        gV_tan = g_V[:, 5:] - V @ (V.T @ g_V[:, 5:])
        nv = la.norm(gV_tan, "fro")
        if nv > 1e-12:
            dV = -gV_tan / nv
            step = lr_v
            for _ in range(5):
                Vf = V[:, 5:] + step * dV
                Vf -= Qvf @ (Qvf.T @ Vf)
                Qvr, _ = la.qr(Vf, mode="economic")
                V_t = np.hstack([Qvf, Qvr])
                Ct, Lt, Rt = _calibrate(U, V_t, T, D, E)
                loss_t, mv_t, _ = loss_grad(_decode(U, V_t, Ct, Lt, Rt), beta)
                if loss_t < loss:
                    V, loss, lr_v = V_t, loss_t, min(0.5, step * 1.3)
                    if mv_t < best_max:
                        best_max, best_UV = mv_t, (U.copy(), V.copy())
                    break
                step *= 0.4
            else:
                lr_v = max(1e-3, lr_v * 0.5)

        C, L, R = _calibrate(U, V, T, D, E)
        loss, _, g_H = loss_grad(_decode(U, V, C, L, R), beta)
        g_U, _ = _pullback(U, V, T, D, E, g_H)
        gU_tan = g_U[:, 1:] - U @ (U.T @ g_U[:, 1:])
        nu = la.norm(gU_tan, "fro")
        if nu > 1e-12:
            dU = -gU_tan / nu
            step = lr_u
            for _ in range(5):
                Uf = U[:, 1:] + step * dU
                Uf -= np.outer(u_fix, u_fix @ Uf)
                Qur, _ = la.qr(Uf, mode="economic")
                U_t = np.hstack([u_fix[:, None], Qur])
                V_t, Qvft = _make_V_cons(U_t, V[:, 5:], T, D, rank)
                Ct, Lt, Rt = _calibrate(U_t, V_t, T, D, E)
                loss_t, mv_t, _ = loss_grad(_decode(U_t, V_t, Ct, Lt, Rt), beta)
                if loss_t < loss:
                    U, V, Qvf, loss, lr_u = U_t, V_t, Qvft, loss_t, min(0.5, step * 1.3)
                    if mv_t < best_max:
                        best_max, best_UV = mv_t, (U.copy(), V.copy())
                    break
                step *= 0.4
            else:
                lr_u = max(1e-3, lr_u * 0.5)

    U, V = best_UV
    C, L, R = _calibrate(U, V, T, D, E)
    return U, V, C, L, R
