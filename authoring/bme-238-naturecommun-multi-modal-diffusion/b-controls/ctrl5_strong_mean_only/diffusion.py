"""Control 5: strong mean-only baseline -- exact mean-matching weights on shared support, ignoring variance/sensitivity."""
import numpy as np
import torch
from scipy.optimize import minimize, nnls
from backbone import GaussianDiffusion


def _fit_mean_only(P, Y, mu_t, lo=1e-7):
    k = P.shape[1]
    rem = 1.0 - k * lo
    dY = Y - mu_t[:, None]

    w = np.full(k, 1.0 / k, dtype=np.float64)
    for _ in range(4):
        Z = np.maximum(P @ w, 1e-12)
        B = (P * dY) / Z[:, None]
        rhs = -lo * B.sum(axis=1) / rem
        scale = max(float(np.linalg.norm(B)), 1.0) * 1e4
        u, _ = nnls(np.vstack([B, np.full((1, k), scale)]), np.append(rhs, scale))
        s = float(u.sum())
        u = np.full(k, 1.0 / k) if s <= 1e-15 else (u / s)
        w = 0.5 * w + 0.5 * (lo + rem * u)
        w /= w.sum()

    def obj_grad(z):
        z0 = z - z.max()
        ez = np.exp(z0)
        u = ez / ez.sum()
        wc = lo + rem * u
        Pw = P * wc[None, :]
        Z = Pw.sum(axis=1, keepdims=True)
        Q = Pw / Z
        mu = (Q * Y).sum(axis=1)
        em = mu - mu_t
        loss = float(np.sum(em ** 2))
        g_w = 2.0 * (em[:, None] * (P / Z) * (Y - mu[:, None])).sum(axis=0)
        g_u = rem * g_w
        g_z = u * (g_u - float(np.dot(u, g_u)))
        return loss, g_z

    z_init = np.log(np.maximum((w - lo) / rem, 1e-12))
    res = minimize(obj_grad, z_init, jac=True, method="L-BFGS-B", options={"maxiter": 30, "ftol": 1e-14})
    z0 = res.x - res.x.max()
    ez = np.exp(z0)
    w = lo + rem * (ez / ez.sum())
    w /= w.sum()
    return w


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        T, N = rna.shape
        _, _, _, _, pr_t, pa_t = block._forward(rna.unsqueeze(1), atac.unsqueeze(1))
        pr = pr_t.detach().cpu().numpy()
        pa = pa_t.detach().cpu().numpy()
        x = rna.detach().cpu().numpy()
        y = atac.detach().cpu().numpy()

        # Pick 4 extreme ATAC hubs + 4 extreme RNA hubs by norm in 2D SVD plane (core-periphery hub skeleton!)
        _, _, Vtx = np.linalg.svd(x, full_matrices=False)
        _, _, Vty = np.linalg.svd(y, full_matrices=False)
        rad_x = np.sum(Vtx[:2] ** 2, axis=0)
        rad_y = np.sum(Vty[:2] ** 2, axis=0)

        min_deg = 4 if N >= 12 else min(degree, N)
        S = np.zeros((N, N), dtype=bool)
        hubs_x = np.argsort(-rad_x, kind="mergesort")[:min_deg]
        hubs_y = np.argsort(-rad_y, kind="mergesort")[:min_deg]
        S[:, hubs_y] = True
        S[hubs_x, :] = True

        # Fill remaining edges up to N*degree by combined radius score
        target = N * degree
        cur = int(S.sum())
        if cur < target:
            cand = [(-(rad_x[i] + rad_y[j]), i, j) for i in range(N) for j in range(N) if not S[i, j]]
            cand.sort()
            for _, i, j in cand[: target - cur]:
                S[i, j] = True
        elif cur > target:
            cand = [(rad_x[i] + rad_y[j], i, j) for i in range(N) for j in range(N) if S[i, j]]
            cand.sort()
            for _, i, j in cand:
                if int(S.sum()) <= target:
                    break
                if int(S[i].sum()) > min_deg and int(S[:, j].sum()) > min_deg:
                    S[i, j] = False

        mu_y = (pr * y[:, None, :]).sum(axis=-1)
        mu_x = (pa * x[:, None, :]).sum(axis=-1)
        W = np.zeros((2, N, N), dtype=np.float64)
        for i in range(N):
            idx = np.where(S[i])[0]
            W[0, i, idx] = _fit_mean_only(pr[:, i, :][:, idx], y[:, idx], mu_y[:, i])
        for j in range(N):
            idx = np.where(S[:, j])[0]
            W[1, idx, j] = _fit_mean_only(pa[:, j, :][:, idx], x[:, idx], mu_x[:, j])
        return torch.from_numpy(W)
