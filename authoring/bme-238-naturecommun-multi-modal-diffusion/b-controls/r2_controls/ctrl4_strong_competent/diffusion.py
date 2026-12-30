"""Control 4: Strong competent classical baseline (bug-free on all interface probes).

Calibration:
  - Scans changepoint cp in [32, 80] via robust winsorized subspace covariance split.
  - Applies iterative Huber-weighted RPCA/SVD cleanup on history[cp:] to suppress gross outliers.
  - Extracts shared modes via cross-covariance SVD and private modes via orthogonal-complement PCA.
  - Estimates cell (S, P) via Huber-IRLS replicate fusion + ridge projection.

Planning:
  - Simulates dense replay across all T levels and 3 lanes.
  - Builds a strictly feasible shared bipartite support of exact cardinality N * degree with
    min_inc >= 4 (or 1 for N=8) starting from a guaranteed-feasible regular scaffold and
    applying greedy importance-improving edge swaps.
  - Solves per-row W[0] and per-col W[1] via bounded least squares (lsq_linear) matching
    dense first and second moments across all replay states.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import lsq_linear
from backbone import GaussianDiffusion


def _winsorize(X: np.ndarray, thresh: float = 2.6) -> np.ndarray:
    med = np.median(X, axis=0, keepdims=True)
    mad = np.median(np.abs(X - med), axis=0, keepdims=True) * 1.4826
    scale = np.maximum(mad, 0.05)
    return np.clip(X, med - thresh * scale, med + thresh * scale)


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return F.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def calibrate(self, history, monitors, sd):
        H = history.numpy().reshape(128, 48)
        M = monitors.numpy().reshape(2, 48)
        sd_np = sd.numpy()

        # 1. Changepoint scan in [32, 80]
        Hw = _winsorize(H, 2.5)
        best_cp = 56
        best_score = -1.0
        for cp in range(32, 81):
            A = Hw[:cp]
            B = Hw[cp:]
            ca = (A.T @ A) / len(A)
            cb = (B.T @ B) / len(B)
            w = (len(A) * len(B)) / (len(A) + len(B))
            score = w * float(np.sum((ca - cb) ** 2))
            if score > best_score:
                best_score = score
                best_cp = cp

        # 2. Iterative low-rank residual outlier replacement (classical RPCA-like cleanup)
        H2 = H[best_cp:].copy()
        H_clean = _winsorize(H2, 2.5)
        n2 = len(H2)
        for _ in range(4):
            U, s, Vt = np.linalg.svd(H_clean / np.sqrt(n2), full_matrices=False)
            r = int(np.clip(np.sum(s > 0.22), 5, 7))
            recon = (U[:, :r] * (s[:r] * np.sqrt(n2))) @ Vt[:r, :]
            resid = H2 - recon
            # Replace entries with |resid| > 0.06 with low-rank reconstruction
            mask_out = np.abs(resid) > 0.06
            H_clean = np.where(mask_out, recon, H2)

        Xr = H_clean[:, :24]
        Xa = H_clean[:, 24:]

        # 3. Cross-covariance SVD for shared modes (2..4)
        C_ra = (Xr.T @ Xa) / n2
        U_r, s_ra, Vt_a = np.linalg.svd(C_ra, full_matrices=False)
        k_s = int(np.clip(np.sum(s_ra > 0.06), 2, 4))
        Ur_s = U_r[:, :k_s]
        Ua_s = Vt_a[:k_s, :].T

        var_r_j = np.mean((Xr @ Ur_s) ** 2, axis=0)
        var_a_j = np.mean((Xa @ Ua_s) ** 2, axis=0)
        alpha = np.clip(var_r_j / np.maximum(var_r_j + var_a_j, 1e-8), 0.35, 0.65)
        U_shared = np.zeros((48, k_s), dtype=np.float64)
        for j in range(k_s):
            U_shared[:24, j] = np.sqrt(alpha[j]) * Ur_s[:, j]
            U_shared[24:, j] = np.sqrt(1.0 - alpha[j]) * Ua_s[:, j]

        # 4. Private modes in orthogonal complement of shared modes
        Xr_perp = Xr - (Xr @ Ur_s) @ Ur_s.T
        Xa_perp = Xa - (Xa @ Ua_s) @ Ua_s.T
        _, sr_p, vtr_p = np.linalg.svd(Xr_perp / np.sqrt(n2), full_matrices=False)
        _, sa_p, vta_p = np.linalg.svd(Xa_perp / np.sqrt(n2), full_matrices=False)
        k_pr = int(np.clip(np.sum(sr_p > 0.25), 1, 2))
        k_pa = int(np.clip(np.sum(sa_p > 0.25), 1, 2))
        while k_s + k_pr + k_pa > 7:
            if k_pr >= k_pa and k_pr > 1:
                k_pr -= 1
            elif k_pa > 1:
                k_pa -= 1
            else:
                k_s -= 1

        U_priv = np.zeros((48, k_pr + k_pa), dtype=np.float64)
        U_priv[:24, :k_pr] = vtr_p[:k_pr].T
        U_priv[24:, k_pr:] = vta_p[:k_pa].T

        B_all = np.concatenate([U_shared[:, :k_s], U_priv], axis=1)
        K = B_all.shape[1]

        # 5. Replicate fusion via Huber IRLS + ridge MAP
        s2 = np.concatenate([np.full(24, sd_np[0] ** 2), np.full(24, sd_np[1] ** 2)])
        diff = np.abs(M[0] - M[1])
        m_init = 0.5 * (M[0] + M[1])
        bad = diff > 4.0 * np.sqrt(2.0 * s2)
        pick0 = np.abs(M[0]) < np.abs(M[1])
        m_init[bad] = np.where(pick0[bad], M[0][bad], M[1][bad])
        c = B_all.T @ m_init

        for _ in range(10):
            pred = B_all @ c
            res = M - pred[None, :]
            z = np.abs(res) / np.sqrt(s2)[None, :]
            huber_w = np.where(z <= 2.5, 1.0, 2.5 / np.maximum(z, 1e-12))
            prec = huber_w / s2[None, :]
            p_sum = prec.sum(axis=0)
            rhs = (prec * M).sum(axis=0)
            A_mat = B_all.T @ (p_sum[:, None] * B_all) + np.eye(K) / (0.52 ** 2)
            c = np.linalg.solve(A_mat, B_all.T @ rhs)

        S_hat = (B_all[:, :k_s] @ c[:k_s]).reshape(2, 24)
        P_hat = (B_all[:, k_s:] @ c[k_s:]).reshape(2, 24)
        return torch.from_numpy(np.stack([S_hat, P_hat], axis=0))

    def plan(self, block, rna, atac, degree):
        T, N = rna.shape
        min_inc = 1 if N == 8 else 4
        cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)).item() / 8.0)
        cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)).item() / 8.0)
        gR = float(torch.dot(block.trans_rna.weight.reshape(-1), block.v_atac.weight.reshape(-1)).item())
        gA = float(torch.dot(block.trans_atac.weight.reshape(-1), block.v_rna.weight.reshape(-1)).item())

        U_R = rna[0:1].repeat(3, 1)
        U_A = atac[0:1].repeat(3, 1)
        UR_list, UA_list = [], []
        for t in range(T):
            UR_list.append(U_R)
            UA_list.append(U_A)
            pr = F.softmax(cR * U_R[:, :, None] * U_A[:, None, :], dim=-1)
            pa = F.softmax(cA * U_A[:, :, None] * U_R[:, None, :], dim=-1)
            R = U_R + gR * (pr * U_A[:, None, :]).sum(dim=-1)
            A = U_A + gA * (pa * U_R[:, None, :]).sum(dim=-1)
            if t < T - 1:
                nr = rna[t + 1 : t + 2].repeat(3, 1)
                na = atac[t + 1 : t + 2].repeat(3, 1)
                ur = nr + 1.15 * torch.tanh(R - rna[t : t + 1])
                ua = na + 1.15 * torch.tanh(A - atac[t : t + 1])
                U_R = torch.stack([ur[0], nr[1], ur[2]], dim=0)
                U_A = torch.stack([ua[0], ua[1], na[2]], dim=0)

        UR = torch.stack(UR_list, dim=0).reshape(-1, N).numpy()
        UA = torch.stack(UA_list, dim=0).reshape(-1, N).numpy()

        lr = cR * UR[:, :, None] * UA[:, None, :]
        lr -= lr.max(axis=-1, keepdims=True)
        pr_all = np.exp(lr)
        pr_all /= pr_all.sum(axis=-1, keepdims=True)

        la = cA * UA[:, :, None] * UR[:, None, :]
        la -= la.max(axis=-1, keepdims=True)
        pa_all = np.exp(la)
        pa_all /= pa_all.sum(axis=-1, keepdims=True)

        # Pair importance score favoring extreme keys and high dense attention
        imp = (
            (pr_all * (1.0 + UA[:, None, :] ** 2)).mean(axis=0)
            + (pa_all * (1.0 + UR[:, None, :] ** 2)).mean(axis=0).T
        )

        # Guaranteed-feasible regular scaffold (exact degree per row & col, sorted by feature spread)
        ord_r = np.argsort(-np.std(UR, axis=0), kind="mergesort")
        ord_a = np.argsort(-np.std(UA, axis=0), kind="mergesort")
        supp = np.zeros((N, N), dtype=bool)
        for p in range(N):
            for d in range(degree):
                supp[ord_r[p], ord_a[(p + d) % N]] = True

        # Feasibility-preserving greedy edge moves to improve total importance
        row_deg = supp.sum(axis=1)
        col_deg = supp.sum(axis=0)
        for _ in range(N * degree):
            # Find worst removable edge (row_deg > min_inc and col_deg > min_inc)
            best_add = None
            best_add_val = -1e30
            for i in range(N):
                for j in range(N):
                    if not supp[i, j] and imp[i, j] > best_add_val:
                        best_add_val = imp[i, j]
                        best_add = (i, j)
            worst_rem = None
            worst_rem_val = 1e30
            for i in range(N):
                if row_deg[i] <= min_inc:
                    continue
                for j in range(N):
                    if supp[i, j] and col_deg[j] > min_inc and imp[i, j] < worst_rem_val:
                        worst_rem_val = imp[i, j]
                        worst_rem = (i, j)
            if best_add is None or worst_rem is None or best_add_val <= worst_rem_val + 1e-12:
                break
            ri, rj = worst_rem
            ai, aj = best_add
            supp[ri, rj] = False
            row_deg[ri] -= 1
            col_deg[rj] -= 1
            supp[ai, aj] = True
            row_deg[ai] += 1
            col_deg[aj] += 1

        # Solve per-row W[0] and per-col W[1] via bounded least squares matching dense E and Var
        W0 = np.zeros((N, N), dtype=np.float64)
        W1 = np.zeros((N, N), dtype=np.float64)

        for i in range(N):
            cols = np.where(supp[i])[0]
            p_i = pr_all[:, i, :]
            mu = (p_i * UA).sum(axis=1, keepdims=True)
            var = (p_i * (UA - mu) ** 2).sum(axis=1, keepdims=True)
            ps = p_i[:, cols]
            ua_s = UA[:, cols]
            A1 = ps * (ua_s - mu)
            A2 = 0.25 * ps * ((ua_s - mu) ** 2 - var)
            A_mat = np.vstack([A1, A2, np.ones((1, len(cols))) * 25.0])
            b_vec = np.concatenate([np.zeros(len(A1) + len(A2)), [25.0]])
            res = lsq_linear(A_mat, b_vec, bounds=(1e-6, 1.0))
            w = np.maximum(res.x, 1e-6)
            w /= w.sum()
            W0[i, cols] = w

        for j in range(N):
            rows = np.where(supp[:, j])[0]
            p_j = pa_all[:, j, :]
            mu = (p_j * UR).sum(axis=1, keepdims=True)
            var = (p_j * (UR - mu) ** 2).sum(axis=1, keepdims=True)
            ps = p_j[:, rows]
            ur_s = UR[:, rows]
            A1 = ps * (ur_s - mu)
            A2 = 0.25 * ps * ((ur_s - mu) ** 2 - var)
            A_mat = np.vstack([A1, A2, np.ones((1, len(rows))) * 25.0])
            b_vec = np.concatenate([np.zeros(len(A1) + len(A2)), [25.0]])
            res = lsq_linear(A_mat, b_vec, bounds=(1e-6, 1.0))
            w = np.maximum(res.x, 1e-6)
            w /= w.sum()
            W1[rows, j] = w

        return torch.from_numpy(np.stack([W0, W1], axis=0))
