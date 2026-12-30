"""Control 4 (upgraded strong competent baseline): exact sparse + exact 3-lane dense replay + quantile-spanning shared support + damped Gauss-Newton moment+variance fitting."""
import numpy as np
import torch
from backbone import GaussianDiffusion


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        T, N = rna.shape
        cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)).item() / 8.0)
        cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)).item() / 8.0)
        gR = float(torch.dot(block.trans_rna.weight.reshape(-1), block.v_atac.weight.reshape(-1)).item())
        gA = float(torch.dot(block.trans_atac.weight.reshape(-1), block.v_rna.weight.reshape(-1)).item())

        # 1. Exact dense 3-lane replay
        Xr = rna.numpy()
        Xa = atac.numpy()
        Ur_list, Ua_list = [], []
        Ur = np.repeat(Xr[0:1], 3, axis=0)
        Ua = np.repeat(Xa[0:1], 3, axis=0)
        for t in range(T):
            Ur_list.append(Ur.copy())
            Ua_list.append(Ua.copy())
            if t < T - 1:
                l_ra = cR * Ur[:, :, None] * Ua[:, None, :]
                l_ra -= l_ra.max(axis=-1, keepdims=True)
                p_ra = np.exp(l_ra)
                p_ra /= p_ra.sum(axis=-1, keepdims=True)
                R = Ur + gR * np.einsum("bij,bj->bi", p_ra, Ua)

                l_ar = cA * Ua[:, :, None] * Ur[:, None, :]
                l_ar -= l_ar.max(axis=-1, keepdims=True)
                p_ar = np.exp(l_ar)
                p_ar /= p_ar.sum(axis=-1, keepdims=True)
                A = Ua + gA * np.einsum("bji,bi->bj", p_ar, Ur)

                fb_r = Xr[t + 1][None, :] + 1.15 * np.tanh(R - Xr[t][None, :])
                fb_a = Xa[t + 1][None, :] + 1.15 * np.tanh(A - Xa[t][None, :])
                Ur = np.stack([fb_r[0], Xr[t + 1], fb_r[2]], axis=0)
                Ua = np.stack([fb_a[0], fb_a[1], Xa[t + 1]], axis=0)

        Ur_all = np.concatenate(Ur_list, axis=0)  # (S, N)
        Ua_all = np.concatenate(Ua_list, axis=0)  # (S, N)

        l_ra = cR * Ur_all[:, :, None] * Ua_all[:, None, :]
        l_ra -= l_ra.max(axis=-1, keepdims=True)
        P_ra = np.exp(l_ra)
        P_ra /= P_ra.sum(axis=-1, keepdims=True)
        mu_a_star = np.einsum("sij,sj->si", P_ra, Ua_all)
        var_a_star = np.einsum("sij,sij->si", P_ra, (Ua_all[:, None, :] - mu_a_star[:, :, None]) ** 2)

        l_ar = cA * Ua_all[:, :, None] * Ur_all[:, None, :]
        l_ar -= l_ar.max(axis=-1, keepdims=True)
        P_ar = np.exp(l_ar)
        P_ar /= P_ar.sum(axis=-1, keepdims=True)
        mu_r_star = np.einsum("sji,si->sj", P_ar, Ur_all)
        var_r_star = np.einsum("sji,sji->sj", P_ar, (Ur_all[:, None, :] - mu_r_star[:, :, None]) ** 2)

        # 2. Quadrature-inspired shared support:
        # Start with a deterministic degree-regular bipartite graph ordered by mean key coordinates
        # so every RNA row and every ATAC column spans the full range of key values (low, mid, high).
        r_ord = np.argsort(Ur_all.mean(axis=0), kind="mergesort")
        a_ord = np.argsort(Ua_all.mean(axis=0), kind="mergesort")
        # Spread `degree` evenly spaced strata across [0, N-1]
        base_offsets = np.linspace(0, N - 1, degree, dtype=int)
        # Ensure unique offsets
        used = set()
        offsets = []
        for off in base_offsets:
            o = int(off)
            while o in used:
                o = (o + 1) % N
            used.add(o)
            offsets.append(o)

        support = np.zeros((N, N), dtype=bool)
        for idx_r, r in enumerate(r_ord):
            for off in offsets:
                c = a_ord[(idx_r + off) % N]
                support[r, c] = True

        # 3. Fit log-weights per RNA row and per ATAC col via damped Gauss-Newton on dense trajectory
        def fit_row_weights(logits_si, vals_s, mu_star_s, var_star_s, cols):
            k = len(cols)
            x_sub = vals_s[:, cols]      # (S, k)
            L_sub = logits_si[:, cols]   # (S, k)
            theta = np.zeros(k, dtype=np.float64)
            w_var = 0.35
            for _ in range(18):
                z = L_sub + theta[None, :]
                z -= z.max(axis=1, keepdims=True)
                q = np.exp(z)
                q /= q.sum(axis=1, keepdims=True)

                mu = np.sum(q * x_sub, axis=1)
                dx = x_sub - mu[:, None]
                dx2 = dx * dx
                var = np.sum(q * dx2, axis=1)

                r1 = mu - mu_star_s
                r2 = w_var * (var - var_star_s)
                J1 = q * dx
                J2 = w_var * q * (dx2 - var[:, None])

                H = J1.T @ J1 + J2.T @ J2 + 1e-5 * np.eye(k)
                g = J1.T @ r1 + J2.T @ r2 + 1e-6 * (theta - theta.mean())
                step = np.linalg.solve(H, -g)
                step = np.clip(step, -1.5, 1.5)
                theta = np.clip(theta + step, -12.0, 12.0)
                theta -= theta.mean()
                if np.max(np.abs(step)) < 1e-7:
                    break

            w = np.exp(theta - np.max(theta))
            w /= w.sum()
            w = np.maximum(w, 1e-6)
            w /= w.sum()
            return w

        w0 = np.zeros((N, N), dtype=np.float64)
        w1 = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            cols = np.flatnonzero(support[i])
            w0[i, cols] = fit_row_weights(cR * Ur_all[:, i : i + 1] * Ua_all, Ua_all, mu_a_star[:, i], var_a_star[:, i], cols)
        for j in range(N):
            rows = np.flatnonzero(support[:, j])
            w1[rows, j] = fit_row_weights(cA * Ua_all[:, j : j + 1] * Ur_all, Ur_all, mu_r_star[:, j], var_r_star[:, j], rows)

        return torch.from_numpy(np.stack([w0, w1], axis=0))
