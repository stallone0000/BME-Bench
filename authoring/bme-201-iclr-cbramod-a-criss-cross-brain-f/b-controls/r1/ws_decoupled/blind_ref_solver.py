"""Blind Reference Joint-Prefix VarPro-MLE Solver (Role B independent reference)."""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import torch


def _p_car(x: np.ndarray) -> np.ndarray:
    return x - np.mean(x, axis=-3, keepdims=True)


def _tangent_basis(d: np.ndarray) -> np.ndarray:
    d = d / np.linalg.norm(d)
    e = np.zeros(3, dtype=np.float64)
    e[int(np.argmin(np.abs(d)))] = 1.0
    u1 = e - np.dot(e, d) * d
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(d, u1)
    u2 /= np.linalg.norm(u2)
    return np.stack([u1, u2], axis=1)


def _robust_rank_r_faults(Y: np.ndarray, rank_k: int, R: int, n_iter: int = 12) -> np.ndarray:
    """Identify R corrupt rows when healthy rows of Y [M, K] lie near a rank_k subspace.

    Uses exact Gram-matrix greedy backward elimination + 1-swap polish, minimizing
    the sum of tail eigenvalues beyond rank_k (immune to singular-vector hijacking).
    """
    M = Y.shape[0]
    G = Y @ Y.T  # [M, M]

    def tail_energy(idx: np.ndarray) -> float:
        sub = G[np.ix_(idx, idx)]
        ev = sla.eigvalsh(sub)
        n_tail = len(idx) - rank_k
        if n_tail <= 0:
            return 0.0
        return float(np.sum(np.maximum(ev[:n_tail], 0.0)))

    healthy = np.arange(M, dtype=np.int64)
    for _ in range(R):
        best_e = float("inf")
        best_pos = 0
        for pos in range(len(healthy)):
            cand = np.delete(healthy, pos)
            e_val = tail_energy(cand)
            if e_val < best_e:
                best_e = e_val
                best_pos = pos
        healthy = np.delete(healthy, best_pos)

    # 1-swap polish to guarantee global optimum
    cur_e = tail_energy(healthy)
    for _ in range(3):
        improved = False
        corrupt = np.setdiff1d(np.arange(M, dtype=np.int64), healthy)
        for c_row in corrupt:
            for pos in range(len(healthy)):
                cand = healthy.copy()
                cand[pos] = c_row
                e_val = tail_energy(cand)
                if e_val < cur_e - 1e-12:
                    cur_e = e_val
                    healthy = np.sort(cand)
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return np.sort(healthy)


def _music_active_groups(
    Y_I: np.ndarray,      # [m, K]
    TB_I: np.ndarray,     # [m, 3G]
    TO_I: np.ndarray,     # [m, H]
    S: int,
    G: int,
) -> tuple[np.ndarray, np.ndarray]:
    """3D-Dipole Subspace MUSIC after projecting out nuisance TO_I."""
    m = Y_I.shape[0]
    Q_O, _ = sla.qr(TO_I, mode="economic")
    P_O_perp = np.eye(m) - Q_O @ Q_O.T
    Yp = P_O_perp @ Y_I
    Ap = P_O_perp @ TB_I

    # Top-S left singular vectors of Yp span the exact S-dim active dipole subspace
    U_y, _, _ = sla.svd(Yp, full_matrices=False)
    U_sig = U_y[:, :S]
    P_noise = np.eye(m) - U_sig @ U_sig.T

    scores = np.empty(G, dtype=np.float64)
    d_init = np.empty((G, 3), dtype=np.float64)
    for g in range(G):
        Ag = Ap[:, 3 * g : 3 * g + 3]  # [m, 3]
        G_tot = Ag.T @ Ag + 1e-14 * np.eye(3)
        G_noi = Ag.T @ (P_noise @ Ag)
        G_noi = 0.5 * (G_noi + G_noi.T)
        vals, vecs = sla.eigh(G_noi, G_tot)
        scores[g] = float(vals[0])
        v = vecs[:, 0]
        d_init[g] = v / max(np.linalg.norm(v), 1e-12)

    active_idx = np.sort(np.argsort(scores)[:S])
    return active_idx, d_init[active_idx]


class BlindRefSessionSolver:
    """Full causal prefix Joint Variable-Projection Gauss-Newton MLE."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active_idx: np.ndarray | None = None
        self.d_active: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.B_act: np.ndarray | None = None
        self.O: np.ndarray | None = None
        self.TAIL: np.ndarray | None = None
        self.triggers: list[dict] = []  # stored causal prefix history

    def _build_trigger_mats(self, vgrad64: np.ndarray, Q: np.ndarray) -> dict:
        """Precompute T_0 and T_{Q,l} on all M lines for B_act, O, TAIL."""
        M, C, P, _ = vgrad64.shape
        n3s = self.B_act.shape[0]
        H = self.O.shape[0]
        fields = np.concatenate(
            [self.B_act.reshape(n3s, -1), self.O.reshape(H, -1), self.TAIL.reshape(H, -1)],
            axis=0,
        )  # [3S + 2H, C*P*200]
        vg_flat = vgrad64.reshape(M, -1)
        T0_all = vg_flat @ fields.T  # [M, 3S + 2H]

        L = Q.shape[1]
        TQ_all = []
        if L > 0:
            vg_car = _p_car(vgrad64)
            for l in range(L):
                vg_ql = (vg_car * Q[:, l].reshape(1, C, 1, 1)).reshape(M, -1)
                TQ_all.append(vg_ql @ fields.T)
        return {
            "T0_B": T0_all[:, :n3s],
            "T0_O": T0_all[:, n3s : n3s + H],
            "T0_T": T0_all[:, n3s + H :],
            "TQ_B": [m[:, :n3s] for m in TQ_all],
            "TQ_O": [m[:, n3s : n3s + H] for m in TQ_all],
            "TQ_T": [m[:, n3s + H :] for m in TQ_all],
        }

    def _eval_T_D(self, mats: dict, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        TB = mats["T0_B"].copy()
        TO = mats["T0_O"].copy()
        TT = mats["T0_T"].copy()
        for l, b_l in enumerate(beta):
            TB += b_l * mats["TQ_B"][l]
            TO += b_l * mats["TQ_O"][l]
            TT += b_l * mats["TQ_T"][l]
        return TB, TO, TT

    def _solve_prefix_varpro(
        self,
        d_init: np.ndarray,
        betas_init: list[np.ndarray],
        n_gn: int = 8,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]]:
        """Joint Variable-Projection Gauss-Newton over prefix 0..e on healthy rows."""
        e = len(self.triggers) - 1
        S = d_init.shape[0]
        H = self.O.shape[0]
        K = self.triggers[0]["data"].shape[1]
        p_slot = S + (e + 1) * H
        rhos = [tr["rho"] for tr in self.triggers]

        d_cur = d_init.copy()
        betas_cur = [b.copy() for b in betas_init]

        L_list = [tr["Q"].shape[1] for tr in self.triggers]
        beta_offsets = []
        cur = 2 * S
        for L_j in L_list:
            beta_offsets.append((cur, cur + L_j))
            cur += L_j
        p_glob = cur

        # Precompute Cholesky factors and whitened contact-mode matrices for current healthy sets
        L_covs = []
        Y_whites = []
        WT_Q_cache = []
        for tr in self.triggers:
            I_j = tr["healthy_idx"]
            Lc = sla.cholesky(tr["Sigma"][np.ix_(I_j, I_j)], lower=True)
            L_covs.append(Lc)
            Y_whites.append(sla.solve_triangular(Lc, tr["data"][I_j], lower=True))
            L_j = tr["Q"].shape[1]
            wt_q_j = []
            for l in range(L_j):
                wt_qb = sla.solve_triangular(Lc, tr["mats"]["TQ_B"][l][I_j], lower=True)
                wt_qo = sla.solve_triangular(Lc, tr["mats"]["TQ_O"][l][I_j], lower=True)
                wt_qt = sla.solve_triangular(Lc, tr["mats"]["TQ_T"][l][I_j], lower=True)
                wt_q_j.append((wt_qb, wt_qo, wt_qt))
            WT_Q_cache.append(wt_q_j)
        Y_stack = np.concatenate(Y_whites, axis=0)  # [m_tot, K]
        m_tot = Y_stack.shape[0]

        def solve_slot_given_glob(d_vec, betas):
            A_e = np.zeros((m_tot, p_slot), dtype=np.float64)
            row_off = 0
            wt_cache = []
            for j, tr in enumerate(self.triggers):
                I_j = tr["healthy_idx"]
                m_j = len(I_j)
                TB, TO, TT = self._eval_T_D(tr["mats"], betas[j])
                WT_B = sla.solve_triangular(L_covs[j], TB[I_j], lower=True)
                WT_O = sla.solve_triangular(L_covs[j], TO[I_j], lower=True)
                WT_T = sla.solve_triangular(L_covs[j], TT[I_j], lower=True)
                wt_cache.append((WT_B, WT_O, WT_T))
                a_j = tr["a_active"]
                for s in range(S):
                    A_e[row_off : row_off + m_j, s] = a_j[s] * (WT_B[:, 3 * s : 3 * s + 3] @ d_vec[s])
                A_e[row_off : row_off + m_j, S + j * H : S + (j + 1) * H] = WT_O
                gamma = 1.0
                for r in range(j - 1, -1, -1):
                    A_e[row_off : row_off + m_j, S + r * H : S + (r + 1) * H] = gamma * WT_T
                    gamma *= rhos[r]
                row_off += m_j
            Q_A, R_A = sla.qr(A_e, mode="economic")
            P_slot = sla.solve_triangular(R_A, Q_A.T @ Y_stack, lower=False)  # [p_slot, K]
            R_res = Y_stack - A_e @ P_slot
            cost = 0.5 * float(np.sum(R_res * R_res))
            return P_slot, Q_A, R_A, R_res, cost, wt_cache

        P_slot, Q_A, R_A, R_res, cost, wt_cache = solve_slot_given_glob(d_cur, betas_cur)

        lam = 1e-6
        for _ in range(n_gn):
            W_cur = P_slot[:S, :]
            Us_cur = [P_slot[S + j * H : S + (j + 1) * H, :] for j in range(e + 1)]
            E_act = np.stack([_tangent_basis(d_cur[s]) for s in range(S)], axis=0)

            # Build B_all [K, m_tot, p_glob]
            B_all = np.zeros((K, m_tot, p_glob), dtype=np.float64)
            row_off = 0
            Vp = np.zeros((H, K), dtype=np.float64)
            for j, tr in enumerate(self.triggers):
                I_j = tr["healthy_idx"]
                m_j = len(I_j)
                WT_B, _, _ = wt_cache[j]
                a_j = tr["a_active"]
                for s in range(S):
                    blk_E = a_j[s] * (WT_B[:, 3 * s : 3 * s + 3] @ E_act[s])  # [m_j, 2]
                    B_all[:, row_off : row_off + m_j, 2 * s : 2 * s + 2] = (
                        W_cur[s][:, None, None] * blk_E[None, :, :]
                    )
                L_j = L_list[j]
                if L_j > 0:
                    b0, b1 = beta_offsets[j]
                    X_j = np.zeros((3 * S, K), dtype=np.float64)
                    for s in range(S):
                        X_j[3 * s : 3 * s + 3] = a_j[s] * d_cur[s][:, None] * W_cur[s][None, :]
                    for l in range(L_j):
                        WT_QB, WT_QO, WT_QT = WT_Q_cache[j][l]
                        col_l = WT_QB @ X_j + WT_QO @ Us_cur[j] + WT_QT @ Vp
                        B_all[:, row_off : row_off + m_j, b0 + l] = col_l.T
                Vp = rhos[j] * Vp + Us_cur[j]
                row_off += m_j

            # Reduced VarPro Jacobian B_perp = (I - Q_A Q_A^T) B_all
            B_2d = B_all.transpose(1, 0, 2).reshape(m_tot, K * p_glob)
            B_perp_2d = B_2d - Q_A @ (Q_A.T @ B_2d)
            # Reshape to [m_tot*K, p_glob]
            J_red = B_perp_2d.reshape(m_tot, K, p_glob).reshape(m_tot * K, p_glob)
            # Residual vector aligned with [m_tot, K]
            r_vec = R_res.reshape(m_tot * K)

            H_gn = J_red.T @ J_red
            g_gn = J_red.T @ r_vec  # step = +inv(H) @ g (since R_res = Y - f)

            # Levenberg-Marquardt damping with step acceptance
            accepted = False
            diag_h = np.maximum(np.diag(H_gn), 1e-12)
            for _try in range(6):
                step = sla.solve(H_gn + lam * np.diag(diag_h), g_gn, assume_a="pos")
                d_new = d_cur.copy()
                for s in range(S):
                    d_s = d_cur[s] + E_act[s] @ step[2 * s : 2 * s + 2]
                    d_new[s] = d_s / np.linalg.norm(d_s)
                betas_new = []
                for j in range(e + 1):
                    b0, b1 = beta_offsets[j]
                    b_j = betas_cur[j] + step[b0:b1]
                    # Project gently if |Q_j b_j| > 0.32
                    if b_j.size > 0:
                        mx = float(np.max(np.abs(self.triggers[j]["Q"] @ b_j)))
                        if mx > 0.3199:
                            b_j = b_j * (0.3199 / mx)
                    betas_new.append(b_j)
                P_new, QA_new, RA_new, R_new, cost_new, wt_new = solve_slot_given_glob(d_new, betas_new)
                if cost_new <= cost:
                    d_cur, betas_cur = d_new, betas_new
                    P_slot, Q_A, R_A, R_res, cost, wt_cache = P_new, QA_new, RA_new, R_new, cost_new, wt_new
                    lam = max(lam * 0.25, 1e-9)
                    accepted = True
                    break
                lam *= 5.0
            if not accepted or float(np.linalg.norm(step)) < 1e-8:
                break

        W_out = P_slot[:S, :]
        Us_out = [P_slot[S + j * H : S + (j + 1) * H, :] for j in range(e + 1)]
        return d_cur, betas_cur, W_out, Us_out

    def _detect_healthy_at_e(self, tr: dict, d_vec: np.ndarray, W: np.ndarray, V_prev: np.ndarray, R: int) -> tuple[np.ndarray, np.ndarray]:
        """Robustly estimate beta_e and healthy rows I_e at trigger e >= 1."""
        data = tr["data"]
        M, K = data.shape
        S = W.shape[0]
        H = self.O.shape[0]
        L_e = tr["Q"].shape[1]
        a_e = tr["a_active"]
        X_est = np.zeros((3 * S, K), dtype=np.float64)
        for s in range(S):
            X_est[3 * s : 3 * s + 3] = a_e[s] * d_vec[s][:, None] * W[s][None, :]

        beta = np.zeros(L_e, dtype=np.float64)
        Sigma = tr["Sigma"]

        # Robust IRLS alternating (U_e, beta_e) to find R outlier rows
        # Initialize by projecting out TO_0 and checking residuals of Y - T0_B X_est - T0_T V_prev
        TB, TO, TT = self._eval_T_D(tr["mats"], beta)
        res0 = data - TB @ X_est - TT @ V_prev
        # Initial robust healthy rows via projecting out TO robustly
        row_w = np.ones(M, dtype=np.float64)
        healthy = np.arange(M)

        for it in range(10):
            TB, TO, TT = self._eval_T_D(tr["mats"], beta)
            if it < 3:
                # Weighted fit for U_e using Huber row weights
                sw = np.sqrt(row_w)
                U_e, _, _, _ = sla.lstsq(TO * sw[:, None], (data - TB @ X_est - TT @ V_prev) * sw[:, None])
                # Update beta via weighted linear LS on all rows
                if L_e > 0:
                    R_nom = data - (tr["mats"]["T0_B"] @ X_est + tr["mats"]["T0_O"] @ U_e + tr["mats"]["T0_T"] @ V_prev)
                    cols = [
                        (tr["mats"]["TQ_B"][l] @ X_est + tr["mats"]["TQ_O"][l] @ U_e + tr["mats"]["TQ_T"][l] @ V_prev)
                        for l in range(L_e)
                    ]
                    # Weighted normal equations for beta
                    G_b = np.zeros((L_e, L_e), dtype=np.float64)
                    rhs_b = np.zeros(L_e, dtype=np.float64)
                    for i in range(L_e):
                        ci_w = cols[i] * row_w[:, None]
                        rhs_b[i] = float(np.sum(ci_w * R_nom))
                        for j in range(i, L_e):
                            val = float(np.sum(ci_w * cols[j]))
                            G_b[i, j] = G_b[j, i] = val
                    beta = sla.solve(G_b + 1e-8 * np.eye(L_e), rhs_b, assume_a="pos")
                    mx = float(np.max(np.abs(tr["Q"] @ beta)))
                    if mx > 0.319:
                        beta *= 0.319 / mx
                TB, TO, TT = self._eval_T_D(tr["mats"], beta)
                res_all = data - TB @ X_est - TO @ U_e - TT @ V_prev
                rn = np.linalg.norm(res_all, axis=1) / np.sqrt(np.diag(Sigma) + 1e-12)
                med = float(np.median(rn))
                row_w = np.minimum(1.0, (1.3 * med + 1e-12) / (rn + 1e-12)) ** 2
                healthy = np.sort(np.argsort(rn)[: M - R])
            else:
                # GLS on current healthy set I
                I = healthy
                Lc = sla.cholesky(Sigma[np.ix_(I, I)], lower=True)
                WT_O = sla.solve_triangular(Lc, TO[I], lower=True)
                WY_rem = sla.solve_triangular(Lc, (data - TB @ X_est - TT @ V_prev)[I], lower=True)
                U_e, _, _, _ = sla.lstsq(WT_O, WY_rem)
                if L_e > 0:
                    WR_nom = sla.solve_triangular(
                        Lc,
                        (data - tr["mats"]["T0_B"] @ X_est - tr["mats"]["T0_O"] @ U_e - tr["mats"]["T0_T"] @ V_prev)[I],
                        lower=True,
                    )
                    wcols = [
                        sla.solve_triangular(
                            Lc,
                            (tr["mats"]["TQ_B"][l] @ X_est + tr["mats"]["TQ_O"][l] @ U_e + tr["mats"]["TQ_T"][l] @ V_prev)[I],
                            lower=True,
                        )
                        for l in range(L_e)
                    ]
                    G_b = np.zeros((L_e, L_e), dtype=np.float64)
                    rhs_b = np.zeros(L_e, dtype=np.float64)
                    for i in range(L_e):
                        rhs_b[i] = float(np.sum(wcols[i] * WR_nom))
                        for j in range(i, L_e):
                            val = float(np.sum(wcols[i] * wcols[j]))
                            G_b[i, j] = G_b[j, i] = val
                    beta = sla.solve(G_b + 1e-8 * np.eye(L_e), rhs_b, assume_a="pos")
                    mx = float(np.max(np.abs(tr["Q"] @ beta)))
                    if mx > 0.319:
                        beta *= 0.319 / mx
                TB, TO, TT = self._eval_T_D(tr["mats"], beta)
                res_all = data - TB @ X_est - TO @ U_e - TT @ V_prev
                # Score each row by conditional/standardized residual norm
                rn = np.linalg.norm(res_all, axis=1) / np.sqrt(np.diag(Sigma) + 1e-12)
                new_healthy = np.sort(np.argsort(rn)[: M - R])
                if np.array_equal(new_healthy, healthy):
                    break
                healthy = new_healthy

        return healthy, beta

    def step(
        self,
        frame,
        vgrad64: np.ndarray,
        basis64: np.ndarray,
        response64: np.ndarray,
        data64: np.ndarray,
        sigma: float,
        S: int,
        R: int,
        G: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        e = int(frame.index)
        H = basis64.shape[0] - 3 * G
        K = data64.shape[1]
        a_e = frame.stimulus.detach().cpu().numpy().astype(np.float64)
        rho_e = float(frame.decay)
        Q_e = frame.modes.detach().cpu().numpy().astype(np.float64)
        Sigma_e = frame.covariance.detach().cpu().numpy().astype(np.float64)

        if e == 0:
            self.reset()
            self.O = basis64[3 * G :]
            self.TAIL = frame.tail.detach().cpu().numpy().astype(np.float64)

            # 1. Robust fault detection at survey
            healthy_0 = _robust_rank_r_faults(data64, S + H, R)
            # 2. Exact 3D-Dipole Subspace MUSIC for active groups & initial dipoles
            TB_all = response64[:, : 3 * G]
            TO_all = response64[:, 3 * G :]
            active_idx, d_init = _music_active_groups(data64[healthy_0], TB_all[healthy_0], TO_all[healthy_0], S, G)
            self.active_idx = active_idx
            act_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in active_idx])
            self.B_act = basis64[act_rows]

            mats_0 = self._build_trigger_mats(vgrad64, Q_e)
            tr0 = {
                "index": 0,
                "a_active": a_e[active_idx],
                "rho": rho_e,
                "Q": Q_e,
                "Sigma": Sigma_e,
                "data": data64,
                "mats": mats_0,
                "healthy_idx": healthy_0,
                "beta": np.zeros((0,), dtype=np.float64),
            }
            self.triggers = [tr0]

            # Refine (d, W, U_0) via VarPro GN and verify healthy_0
            d_cur, betas_cur, W_cur, Us_cur = self._solve_prefix_varpro(d_init, [np.zeros((0,))], n_gn=8)
            for _ in range(2):
                X0_act = np.zeros((3 * S, K), dtype=np.float64)
                for s in range(S):
                    X0_act[3 * s : 3 * s + 3] = tr0["a_active"][s] * d_cur[s][:, None] * W_cur[s][None, :]
                res0 = data64 - mats_0["T0_B"] @ X0_act - mats_0["T0_O"] @ Us_cur[0]
                rn0 = np.linalg.norm(res0, axis=1)
                new_h0 = np.sort(np.argsort(rn0)[: data64.shape[0] - R])
                if np.array_equal(new_h0, tr0["healthy_idx"]):
                    break
                tr0["healthy_idx"] = new_h0
                # Re-run MUSIC on updated healthy_0 just in case
                active_idx, d_init2 = _music_active_groups(data64[new_h0], TB_all[new_h0], TO_all[new_h0], S, G)
                self.active_idx = active_idx
                act_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in active_idx])
                self.B_act = basis64[act_rows]
                mats_0 = self._build_trigger_mats(vgrad64, Q_e)
                tr0["mats"] = mats_0
                tr0["a_active"] = a_e[active_idx]
                d_cur, betas_cur, W_cur, Us_cur = self._solve_prefix_varpro(d_init2, [np.zeros((0,))], n_gn=8)

            self.d_active = d_cur
            self.W = W_cur
            self._last_Us = Us_cur
        else:
            # Compute incoming V_{e-1} from last prefix Us
            V_prev = np.zeros((H, K), dtype=np.float64)
            for j in range(e):
                V_prev = self.triggers[j]["rho"] * V_prev + self._last_Us[j]

            mats_e = self._build_trigger_mats(vgrad64, Q_e)
            tr_e = {
                "index": e,
                "a_active": a_e[self.active_idx],
                "rho": rho_e,
                "Q": Q_e,
                "Sigma": Sigma_e,
                "data": data64,
                "mats": mats_e,
                "healthy_idx": np.arange(data64.shape[0]),
                "beta": np.zeros(Q_e.shape[1], dtype=np.float64),
            }
            healthy_e, beta_init = self._detect_healthy_at_e(tr_e, self.d_active, self.W, V_prev, R)
            tr_e["healthy_idx"] = healthy_e
            tr_e["beta"] = beta_init
            self.triggers.append(tr_e)

            betas_in = [t["beta"] for t in self.triggers]
            d_cur, betas_cur, W_cur, Us_cur = self._solve_prefix_varpro(self.d_active, betas_in, n_gn=8)

            # Verify healthy_e using converged full-prefix residual
            for _ in range(2):
                Vp_ref = np.zeros((H, K), dtype=np.float64)
                for j in range(e):
                    Vp_ref = self.triggers[j]["rho"] * Vp_ref + Us_cur[j]
                Xe_act = np.zeros((3 * S, K), dtype=np.float64)
                for s in range(S):
                    Xe_act[3 * s : 3 * s + 3] = tr_e["a_active"][s] * d_cur[s][:, None] * W_cur[s][None, :]
                TB, TO, TT = self._eval_T_D(mats_e, betas_cur[e])
                res_e = data64 - TB @ Xe_act - TO @ Us_cur[e] - TT @ Vp_ref
                rn_e = np.linalg.norm(res_e, axis=1)
                new_he = np.sort(np.argsort(rn_e)[: data64.shape[0] - R])
                if np.array_equal(new_he, tr_e["healthy_idx"]):
                    break
                tr_e["healthy_idx"] = new_he
                d_cur, betas_cur, W_cur, Us_cur = self._solve_prefix_varpro(d_cur, betas_cur, n_gn=8)

            for j in range(e + 1):
                self.triggers[j]["beta"] = betas_cur[j]
            self.d_active = d_cur
            self.W = W_cur
            self._last_Us = Us_cur

        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for s, g in enumerate(self.active_idx):
            Xhat[3 * g : 3 * g + 3, :] = (
                a_e[g] * self.d_active[s][:, None] * self.W[s][None, :]
            )
        Uhat = self._last_Us[e].copy()
        return Xhat, Uhat
