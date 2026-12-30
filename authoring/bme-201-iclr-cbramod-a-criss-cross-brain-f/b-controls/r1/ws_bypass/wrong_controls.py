"""4 Independent Wrong Controls for Role B Discrimination Testing.

Control 1: nop (untouched starter workspace)
Control 2: standalone_bypass (compilable bypass ignoring upstream ArrayModel weights)
Control 3: decoupled_naive (exact calibration + survey MUSIC, but single-trigger OLS without contact loading or tail)
Control 4: strong_competent_baseline (exact calibration + survey MUSIC + exact GLS whitening + full bilinear contact ALS
           + exact fault detection + sequential precision-weighted RLS/Kalman W fusion + plug-in Vhat_{e-1},
           WITHOUT full coupled prefix re-optimization of U_0..U_{e-1} & beta_1..beta_{e-1}!)
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import torch

from blind_ref_solver import (
    _music_active_groups,
    _p_car,
    _robust_rank_r_faults,
)


class DecoupledNaiveSolver:
    """Control 3: Exact survey support, but ignores contact loading, ocular tail, Sigma_e whitening, and prefix fusion."""

    def __init__(self) -> None:
        self.active_idx = None
        self.d_active = None

    def step(self, frame, vgrad64, basis64, response64, data64, sigma, S, R, G):
        e = int(frame.index)
        M, K = data64.shape
        H = basis64.shape[0] - 3 * G
        a_e = frame.stimulus.detach().cpu().numpy().astype(np.float64)
        TB_all = response64[:, : 3 * G]
        TO_all = response64[:, 3 * G :]

        if e == 0:
            healthy = _robust_rank_r_faults(data64, S + H, R)
            self.active_idx, self.d_active = _music_active_groups(
                data64[healthy], TB_all[healthy], TO_all[healthy], S, G
            )
        else:
            healthy = _robust_rank_r_faults(data64, S + H, R)

        # Build nominal single-trigger design (ignores D_e, TAIL V_{e-1}, Sigma_e, and prefix 0..e-1)
        A = np.zeros((len(healthy), S + H), dtype=np.float64)
        for s, g in enumerate(self.active_idx):
            A[:, s] = a_e[g] * (TB_all[healthy, 3 * g : 3 * g + 3] @ self.d_active[s])
        A[:, S:] = TO_all[healthy]
        sol, _, _, _ = sla.lstsq(A, data64[healthy])
        W_e = sol[:S]
        U_e = sol[S:]

        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for s, g in enumerate(self.active_idx):
            Xhat[3 * g : 3 * g + 3] = a_e[g] * self.d_active[s][:, None] * W_e[s][None, :]
        return Xhat, U_e


class StrongSequentialBaselineSolver:
    """Control 4: Genuinely strong, bug-free classical sequential solver.

    Includes:
      - Exact autograd pullback & transfer
      - Exact survey fault detection + 3D-dipole Subspace MUSIC + rank-1 VarPro refinement at e=0
      - Exact GLS whitening by Sigma_e[I_e, I_e]^{-1/2}
      - Exact full bilinear contact loading D_e(B X_e + O U_e + TAIL Vhat_{e-1}) via ALS
      - Exact robust fault rejection at every trigger
      - Precision-weighted sequential RLS/Kalman accumulation for W across triggers 0..e
    Omits ONLY:
      - Joint coupled prefix re-optimization of past U_0..U_{e-1}, beta_1..beta_{e-1}, and d_g
        (uses frozen point-estimate plug-in Vhat_{e-1} and fixed survey d_g!).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active_idx = None
        self.d_active = None
        self.B_act = None
        self.O = None
        self.TAIL = None
        self.V_prev = None
        # Precision-weighted RLS sufficient statistics for W: H_W @ W = rhs_W
        self.H_W = None
        self.rhs_W = None
        self.W_cur = None

    def _build_mats(self, vgrad64: np.ndarray, Q: np.ndarray) -> dict:
        M, C, P, _ = vgrad64.shape
        n3s = self.B_act.shape[0]
        H = self.O.shape[0]
        fields = np.concatenate(
            [self.B_act.reshape(n3s, -1), self.O.reshape(H, -1), self.TAIL.reshape(H, -1)],
            axis=0,
        )
        T0 = vgrad64.reshape(M, -1) @ fields.T
        L = Q.shape[1]
        TQ = []
        if L > 0:
            vg_car = _p_car(vgrad64)
            for l in range(L):
                TQ.append((vg_car * Q[:, l].reshape(1, C, 1, 1)).reshape(M, -1) @ fields.T)
        return {
            "T0_B": T0[:, :n3s], "T0_O": T0[:, n3s : n3s + H], "T0_T": T0[:, n3s + H :],
            "TQ_B": [m[:, :n3s] for m in TQ], "TQ_O": [m[:, n3s : n3s + H] for m in TQ], "TQ_T": [m[:, n3s + H :] for m in TQ],
        }

    def _eval_TD(self, mats: dict, beta: np.ndarray):
        TB = mats["T0_B"].copy()
        TO = mats["T0_O"].copy()
        TT = mats["T0_T"].copy()
        for l, bl in enumerate(beta):
            TB += bl * mats["TQ_B"][l]
            TO += bl * mats["TQ_O"][l]
            TT += bl * mats["TQ_T"][l]
        return TB, TO, TT

    def step(self, frame, vgrad64, basis64, response64, data64, sigma, S, R, G):
        e = int(frame.index)
        M, K = data64.shape
        H = basis64.shape[0] - 3 * G
        a_e = frame.stimulus.detach().cpu().numpy().astype(np.float64)
        rho_e = float(frame.decay)
        Q_e = frame.modes.detach().cpu().numpy().astype(np.float64)
        Sigma_e = frame.covariance.detach().cpu().numpy().astype(np.float64)

        if e == 0:
            self.reset()
            self.O = basis64[3 * G :]
            self.TAIL = frame.tail.detach().cpu().numpy().astype(np.float64)
            healthy = _robust_rank_r_faults(data64, S + H, R)
            TB_all = response64[:, : 3 * G]
            TO_all = response64[:, 3 * G :]
            self.active_idx, d_cur = _music_active_groups(data64[healthy], TB_all[healthy], TO_all[healthy], S, G)
            act_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in self.active_idx])
            self.B_act = basis64[act_rows]
            mats = self._build_mats(vgrad64, Q_e)

            # Refine (d, W, U_0) via ALS at survey (and re-check healthy+MUSIC once if healthy changes)
            for _outer in range(2):
                for _ in range(10):
                    A = np.zeros((len(healthy), S + H), dtype=np.float64)
                    for s in range(S):
                        A[:, s] = mats["T0_B"][healthy, 3 * s : 3 * s + 3] @ d_cur[s]
                    A[:, S:] = mats["T0_O"][healthy]
                    sol, _, _, _ = sla.lstsq(A, data64[healthy])
                    W_cur, U_cur = sol[:S], sol[S:]
                    for s in range(S):
                        other = A @ sol - np.outer(A[:, s], W_cur[s])
                        rem = data64[healthy] - other
                        Bs = mats["T0_B"][healthy, 3 * s : 3 * s + 3]
                        rhs_s = (rem @ W_cur[s]) / max(float(np.dot(W_cur[s], W_cur[s])), 1e-12)
                        d_s, _, _, _ = sla.lstsq(Bs, rhs_s)
                        d_cur[s] = d_s / max(np.linalg.norm(d_s), 1e-12)
                res = data64 - np.column_stack([mats["T0_B"][:, 3 * s : 3 * s + 3] @ d_cur[s] for s in range(S)]) @ W_cur - mats["T0_O"] @ U_cur
                new_healthy = np.sort(np.argsort(np.linalg.norm(res, axis=1))[: M - R])
                if np.array_equal(new_healthy, healthy):
                    break
                healthy = new_healthy
                self.active_idx, d_cur = _music_active_groups(data64[healthy], TB_all[healthy], TO_all[healthy], S, G)
                act_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in self.active_idx])
                self.B_act = basis64[act_rows]
                mats = self._build_mats(vgrad64, Q_e)

            self.d_active = d_cur
            # Store exact Schur-complement precision for W from e=0 (after marginalizing U_0)
            A_w = np.column_stack([mats["T0_B"][healthy, 3 * s : 3 * s + 3] @ d_cur[s] for s in range(S)])
            A_u = mats["T0_O"][healthy]
            Q_u, _ = sla.qr(A_u, mode="economic")
            Aw_perp = A_w - Q_u @ (Q_u.T @ A_w)
            Y_perp = data64[healthy] - Q_u @ (Q_u.T @ data64[healthy])
            self.H_W = Aw_perp.T @ Aw_perp
            self.rhs_W = Aw_perp.T @ Y_perp
            self.W_cur = sla.solve(self.H_W, self.rhs_W, assume_a="pos")
            U_e = sla.lstsq(A_u, data64[healthy] - A_w @ self.W_cur)[0]
            self.V_prev = U_e.copy()
        else:
            mats = self._build_mats(vgrad64, Q_e)
            L_e = Q_e.shape[1]
            a_act = a_e[self.active_idx]
            beta = np.zeros(L_e, dtype=np.float64)
            W_est = self.W_cur.copy()
            V_prev = self.V_prev  # Frozen plug-in state from previous trigger!

            # Robust ALS for (beta, healthy, W_fused, U_e)
            row_w = np.ones(M, dtype=np.float64)
            healthy = np.arange(M)
            U_e = np.zeros((H, K), dtype=np.float64)

            for it in range(12):
                TB, TO, TT = self._eval_TD(mats, beta)
                A_w_full = np.column_stack([a_act[s] * (TB[:, 3 * s : 3 * s + 3] @ self.d_active[s]) for s in range(S)])
                if it < 3:
                    sw = np.sqrt(row_w)
                    U_e = sla.lstsq(TO * sw[:, None], (data64 - A_w_full @ W_est - TT @ V_prev) * sw[:, None])[0]
                    if L_e > 0:
                        X_est = np.zeros((3 * S, K), dtype=np.float64)
                        for s in range(S):
                            X_est[3 * s : 3 * s + 3] = a_act[s] * self.d_active[s][:, None] * W_est[s][None, :]
                        R_nom = data64 - (mats["T0_B"] @ X_est + mats["T0_O"] @ U_e + mats["T0_T"] @ V_prev)
                        cols = [mats["TQ_B"][l] @ X_est + mats["TQ_O"][l] @ U_e + mats["TQ_T"][l] @ V_prev for l in range(L_e)]
                        G_b = np.array([[np.sum(cols[i] * row_w[:, None] * cols[j]) for j in range(L_e)] for i in range(L_e)])
                        rhs_b = np.array([np.sum(cols[i] * row_w[:, None] * R_nom) for i in range(L_e)])
                        beta = sla.solve(G_b + 1e-8 * np.eye(L_e), rhs_b, assume_a="pos")
                        mx = float(np.max(np.abs(Q_e @ beta)))
                        if mx > 0.319:
                            beta *= 0.319 / mx
                    TB, TO, TT = self._eval_TD(mats, beta)
                    A_w_full = np.column_stack([a_act[s] * (TB[:, 3 * s : 3 * s + 3] @ self.d_active[s]) for s in range(S)])
                    res_all = data64 - A_w_full @ W_est - TO @ U_e - TT @ V_prev
                    rn = np.linalg.norm(res_all, axis=1) / np.sqrt(np.diag(Sigma_e) + 1e-12)
                    med = float(np.median(rn))
                    row_w = np.minimum(1.0, (1.3 * med + 1e-12) / (rn + 1e-12)) ** 2
                    healthy = np.sort(np.argsort(rn)[: M - R])
                else:
                    I = healthy
                    Lc = sla.cholesky(Sigma_e[np.ix_(I, I)], lower=True)
                    WA_w = sla.solve_triangular(Lc, A_w_full[I], lower=True)
                    WA_u = sla.solve_triangular(Lc, TO[I], lower=True)
                    WY_adj = sla.solve_triangular(Lc, (data64 - TT @ V_prev)[I], lower=True)
                    # Sequential GLS/RLS fusion of W with prior precision (H_W, rhs_W), marginalizing U_e!
                    Q_u, _ = sla.qr(WA_u, mode="economic")
                    WAw_p = WA_w - Q_u @ (Q_u.T @ WA_w)
                    WY_p = WY_adj - Q_u @ (Q_u.T @ WY_adj)
                    H_new = self.H_W + WAw_p.T @ WAw_p
                    rhs_new = self.rhs_W + WAw_p.T @ WY_p
                    W_est = sla.solve(H_new, rhs_new, assume_a="pos")
                    U_e = sla.lstsq(WA_u, WY_adj - WA_w @ W_est)[0]
                    # Update beta via exact GLS on healthy rows
                    if L_e > 0:
                        X_est = np.zeros((3 * S, K), dtype=np.float64)
                        for s in range(S):
                            X_est[3 * s : 3 * s + 3] = a_act[s] * self.d_active[s][:, None] * W_est[s][None, :]
                        WR_nom = sla.solve_triangular(
                            Lc, (data64 - mats["T0_B"] @ X_est - mats["T0_O"] @ U_e - mats["T0_T"] @ V_prev)[I], lower=True
                        )
                        wcols = [
                            sla.solve_triangular(
                                Lc, (mats["TQ_B"][l] @ X_est + mats["TQ_O"][l] @ U_e + mats["TQ_T"][l] @ V_prev)[I], lower=True
                            )
                            for l in range(L_e)
                        ]
                        G_b = np.array([[np.sum(wcols[i] * wcols[j]) for j in range(L_e)] for i in range(L_e)])
                        rhs_b = np.array([np.sum(wcols[i] * WR_nom) for i in range(L_e)])
                        beta = sla.solve(G_b + 1e-8 * np.eye(L_e), rhs_b, assume_a="pos")
                        mx = float(np.max(np.abs(Q_e @ beta)))
                        if mx > 0.319:
                            beta *= 0.319 / mx
                    TB, TO, TT = self._eval_TD(mats, beta)
                    A_w_full = np.column_stack([a_act[s] * (TB[:, 3 * s : 3 * s + 3] @ self.d_active[s]) for s in range(S)])
                    res_all = data64 - A_w_full @ W_est - TO @ U_e - TT @ V_prev
                    rn = np.linalg.norm(res_all, axis=1)
                    healthy = np.sort(np.argsort(rn)[: M - R])

            # Commit RLS update and plug-in V state
            self.H_W = H_new
            self.rhs_W = rhs_new
            self.W_cur = W_est
            self.V_prev = rho_e * self.V_prev + U_e

        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for s, g in enumerate(self.active_idx):
            Xhat[3 * g : 3 * g + 3, :] = a_e[g] * self.d_active[s][:, None] * self.W_cur[s][None, :]
        return Xhat, U_e
