"""Control 4: strong competent baseline -- 2D SVD stratified regular support + exact nonlinear IRLS/L-BFGS-B simplex weights."""
import numpy as np
import torch
from scipy.optimize import minimize, nnls
from backbone import GaussianDiffusion


def _fit_exact_nl(P, Y, mu_t, var_t, w_var=0.5, lo=1e-7):
    k = P.shape[1]
    rem = 1.0 - k * lo
    dY = Y - mu_t[:, None]
    dV = dY ** 2 - var_t[:, None]

    w = np.full(k, 1.0 / k, dtype=np.float64)
    for _ in range(4):
        Z = np.maximum(P @ w, 1e-12)
        B = np.vstack([(P * dY) / Z[:, None], w_var * (P * dV) / Z[:, None]])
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
        dYc = Y - mu[:, None]
        var = (Q * (dYc ** 2)).sum(axis=1)
        em = mu - mu_t
        ev = var - var_t
        loss = float(np.sum(em ** 2) + (w_var ** 2) * np.sum(ev ** 2))
        g_w = 2.0 * (
            em[:, None] * (P / Z) * dYc
            + (w_var ** 2) * ev[:, None] * (P / Z) * (dYc ** 2 - var[:, None])
        ).sum(axis=0)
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

        # 2D SVD angular ordering for well-spread regular bipartite cubature
        _, _, Vtx = np.linalg.svd(x, full_matrices=False)
        _, _, Vty = np.linalg.svd(y, full_matrices=False)
        ang_x = np.arctan2(Vtx[1], Vtx[0]) if Vtx.shape[0] >= 2 else Vtx[0]
        ang_y = np.arctan2(Vty[1], Vty[0]) if Vty.shape[0] >= 2 else Vty[0]
        ord_x = np.argsort(ang_x, kind="mergesort")
        ord_y = np.argsort(ang_y, kind="mergesort")

        offsets = np.linspace(0, N, degree, endpoint=False).round().astype(int)
        # Ensure unique offsets modulo N
        used = []
        for off in offsets:
            o = int(off) % N
            while o in used:
                o = (o + 1) % N
            used.append(o)

        S = np.zeros((N, N), dtype=bool)
        for r_pos, i in enumerate(ord_x):
            for o in used:
                S[int(i), int(ord_y[(r_pos + o) % N])] = True

        mu_y = (pr * y[:, None, :]).sum(axis=-1)
        var_y = (pr * (y[:, None, :] - mu_y[:, :, None]) ** 2).sum(axis=-1)
        mu_x = (pa * x[:, None, :]).sum(axis=-1)
        var_x = (pa * (x[:, None, :] - mu_x[:, :, None]) ** 2).sum(axis=-1)

        W = np.zeros((2, N, N), dtype=np.float64)
        for i in range(N):
            idx = np.where(S[i])[0]
            W[0, i, idx] = _fit_exact_nl(pr[:, i, :][:, idx], y[:, idx], mu_y[:, i], var_y[:, i])
        for j in range(N):
            idx = np.where(S[:, j])[0]
            W[1, idx, j] = _fit_exact_nl(pa[:, j, :][:, idx], x[:, idx], mu_x[:, j], var_x[:, j])
        return torch.from_numpy(W)
