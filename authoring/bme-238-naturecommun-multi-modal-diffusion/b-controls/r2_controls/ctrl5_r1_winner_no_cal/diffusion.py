"""Control 5: Round 1 winning strategy (omits calibration / zero offsets, strong replay-fitted planner)."""
import sys
import os
import torch

# Reuse Control 4's replay-fitted planner, but omit technical calibration (Round 1 strategy).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctrl4_strong_competent"))
from backbone import GaussianDiffusion
import numpy as np
import torch.nn.functional as F
from scipy.optimize import lsq_linear


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return F.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def calibrate(self, history, monitors, sd):
        # Round 1 did not have technical calibration -> zero estimate
        return torch.zeros_like(monitors)

    def plan(self, block, rna, atac, degree):
        # Strong replay-fitted sparse planner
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

        imp = (
            (pr_all * (1.0 + np.abs(UA[:, None, :]))).mean(axis=0)
            + (pa_all * (1.0 + np.abs(UR[:, None, :]))).mean(axis=0).T
        )
        supp = np.zeros((N, N), dtype=bool)
        for i in range(N):
            supp[i, np.argsort(-imp[i], kind="mergesort")[:min_inc]] = True
        for j in range(N):
            need = min_inc - int(supp[:, j].sum())
            if need > 0:
                cands = [i for i in np.argsort(-imp[:, j], kind="mergesort") if not supp[i, j]]
                for i in cands[:need]:
                    supp[i, j] = True
        target = N * degree
        cur = int(supp.sum())
        if cur > target:
            flat_pos = [(imp[i, j], i, j) for i in range(N) for j in range(N) if supp[i, j]]
            flat_pos.sort(key=lambda x: (x[0], x[1], x[2]))
            for _, i, j in flat_pos:
                if cur == target:
                    break
                if int(supp[i].sum()) > min_inc and int(supp[:, j].sum()) > min_inc:
                    supp[i, j] = False
                    cur -= 1
        elif cur < target:
            flat_neg = [(-imp[i, j], i, j) for i in range(N) for j in range(N) if not supp[i, j]]
            flat_neg.sort(key=lambda x: (x[0], x[1], x[2]))
            for _, i, j in flat_neg[: target - cur]:
                supp[i, j] = True

        W0 = np.zeros((N, N), dtype=np.float64)
        W1 = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            cols = np.where(supp[i])[0]
            p_i = pr_all[:, i, :]
            mu = (p_i * UA).sum(axis=1, keepdims=True)
            var = (p_i * (UA - mu) ** 2).sum(axis=1, keepdims=True)
            ps = p_i[:, cols]
            ua_s = UA[:, cols]
            A_mat = np.vstack([ps * (ua_s - mu), 0.25 * ps * ((ua_s - mu) ** 2 - var), np.ones((1, len(cols))) * 25.0])
            b_vec = np.concatenate([np.zeros(2 * len(p_i)), [25.0]])
            res = lsq_linear(A_mat, b_vec, bounds=(1e-6, 1.0))
            w = np.maximum(res.x, 1e-6); w /= w.sum()
            W0[i, cols] = w
        for j in range(N):
            rows = np.where(supp[:, j])[0]
            p_j = pa_all[:, j, :]
            mu = (p_j * UR).sum(axis=1, keepdims=True)
            var = (p_j * (UR - mu) ** 2).sum(axis=1, keepdims=True)
            ps = p_j[:, rows]
            ur_s = UR[:, rows]
            A_mat = np.vstack([ps * (ur_s - mu), 0.25 * ps * ((ur_s - mu) ** 2 - var), np.ones((1, len(rows))) * 25.0])
            b_vec = np.concatenate([np.zeros(2 * len(p_j)), [25.0]])
            res = lsq_linear(A_mat, b_vec, bounds=(1e-6, 1.0))
            w = np.maximum(res.x, 1e-6); w /= w.sum()
            W1[rows, j] = w
        return torch.from_numpy(np.stack([W0, W1], axis=0))
