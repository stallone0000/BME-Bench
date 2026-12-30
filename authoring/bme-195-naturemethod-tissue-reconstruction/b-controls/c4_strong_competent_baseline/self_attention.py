"""Control 4 (strong competent baseline): exact mixed-model deconfounding + anchor-only GP MLE."""
import numpy as np
from scipy.optimize import minimize
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def transform_node_features(self, node_features, positions, diffusion_time,
                                node_mask, e_mask1=None, e_mask2=None):
        return node_features

    def encode(self, features):
        sec = self.data
        x = features[0].detach().numpy().astype(np.float64)
        anchor = np.asarray(sec["anchor"], dtype=np.float64)
        kind = np.asarray(sec["kind"], dtype=np.int64)
        lane = np.asarray(sec["lane"], dtype=np.int64)
        noise = np.asarray(sec["noise"], dtype=np.float64)
        amp = np.asarray(sec["amp"], dtype=np.float64)
        scales = np.asarray(sec["scales"], dtype=np.float64)
        warp = np.asarray(sec["warp"], dtype=np.float64)

        m = len(anchor)
        n, g = x.shape
        q = n - m

        # 1. Exact mixed-model ridge projection to deconfound kind and lane
        uk = np.unique(kind)
        ul = np.unique(lane)
        z = np.hstack([
            (kind[:, None] == uk[None, :]).astype(np.float64),
            (lane[:, None] == ul[None, :]).astype(np.float64),
        ])
        prior_inv = np.concatenate([
            np.full(len(uk), 1.0 / max(amp[2] ** 2, 1e-8)),
            np.full(len(ul), 1.0 / max(amp[3] ** 2, 1e-8)),
        ])
        w = 1.0 / (amp[0] ** 2 + amp[1] ** 2 + noise ** 2)
        zw = z * w[:, None]
        b_hat = np.linalg.solve(z.T @ zw + np.diag(prior_inv), zw.T @ x)
        xc = x - z @ b_hat

        # 2. Spectral MDS initialization aligned to anchors in warped space
        k_hat = (xc @ xc.T) / g - np.diag(noise ** 2)
        h2_grid = np.linspace(0.0, 12.0, 2401)
        k_grid = (amp[0] ** 2) * np.exp(-h2_grid / (2 * scales[0] ** 2)) + (amp[1] ** 2) * np.exp(-h2_grid / (2 * scales[1] ** 2))
        h2 = np.interp(np.clip(k_hat, k_grid[-1] + 1e-9, k_grid[0]), k_grid[::-1], h2_grid[::-1])
        h2 = 0.5 * (h2 + h2.T)
        np.fill_diagonal(h2, 0.0)
        b_mat = -0.5 * (h2 - h2.mean(axis=1, keepdims=True) - h2.mean(axis=0, keepdims=True) + h2.mean())
        ev, evec = np.linalg.eigh(b_mat)
        idx = np.argsort(ev)[::-1][:2]
        u_mds = evec[:, idx] * np.sqrt(np.maximum(ev[idx], 1e-6))[None, :]

        ua = anchor @ warp
        mt, mm = ua.mean(0), u_mds[:m].mean(0)
        xt, xm = ua - mt, u_mds[:m] - mm
        us, _, vts = np.linalg.svd(xm.T @ xt)
        r_orth = us @ vts
        sc = np.sum((xm @ r_orth) * xt) / max(np.sum(xm * xm), 1e-9)
        r_init = np.clip(((u_mds - mm) @ r_orth * sc + mt)[m:] @ np.linalg.inv(warp), -0.98, 0.98)

        # 3. Anchor-only conditional GP MLE per query (competent, bug-free, but decoupled across queries!)
        dua = ua[:, None, :] - ua[None, :, :]
        h2a = np.sum(dua * dua, axis=-1)
        a02, a12 = amp[0] ** 2, amp[1] ** 2
        s02, s12 = scales[0] ** 2, scales[1] ** 2
        kaa = a02 * np.exp(-h2a / (2 * s02)) + a12 * np.exp(-h2a / (2 * s12)) + np.diag(noise[:m] ** 2)
        kaa_inv = np.linalg.inv(kaa)
        alpha_a = kaa_inv @ xc[:m]

        r8 = r_init.copy()
        for i in range(q):
            xi = xc[m + i]
            v0 = a02 + a12 + noise[m + i] ** 2

            def q_nll(r):
                u = r @ warp
                du = u[None, :] - ua
                d2 = np.sum(du * du, axis=-1)
                e0 = a02 * np.exp(-d2 / (2 * s02))
                e1 = a12 * np.exp(-d2 / (2 * s12))
                k = e0 + e1
                mu = k @ alpha_a
                kv = kaa_inv @ k
                var = max(v0 - float(k @ kv), 1e-4)
                res = xi - mu
                err2 = float(np.sum(res * res)) / g
                val = 0.5 * (np.log(var) + err2 / var)
                dk_mu = -(2.0 / g) * (alpha_a @ res) / var
                dk_var = -(1.0 / var - err2 / (var * var)) * kv
                dk = 0.5 * (dk_mu + 2.0 * dk_var)
                dh = -(e0 / s02 + e1 / s12) * dk
                gu = dh @ du
                return val, (gu @ warp.T)

            r8[i] = minimize(q_nll, r8[i], method="L-BFGS-B", jac=True,
                             bounds=[(-1.0, 1.0), (-1.0, 1.0)], options={"maxiter": 35}).x

        return {"r8": np.clip(r8, -1.0, 1.0), "q": q}
