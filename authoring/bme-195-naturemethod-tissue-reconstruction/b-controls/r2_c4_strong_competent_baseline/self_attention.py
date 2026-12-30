"""Control 4 (Round-2 strong competent baseline encoder):
Exact GP-LVM panel MAP with exact mix, warp, kind, lane, noise, and read covariance.
"""
import numpy as np
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def encode(self, node_features):
        sec = self.data
        anchor = sec["anchor"]
        x = node_features[0].detach().numpy()
        M = len(anchor)
        N, G = x.shape
        Q = N - M
        kind = sec["kind"]
        lane = sec["lane"]
        noise = sec["noise"]
        amp = sec["amp"]
        scales = sec["scales"]
        warp = sec["warp"]
        mix = sec["mix"]
        read = sec["read"]

        # Exact mix deconvolution for GP grid initialization
        Minv = np.linalg.inv(mix)
        x_dec = Minv @ x
        eff_noise = np.diag(noise ** 2) + Minv @ np.diag(read ** 2) @ Minv.T
        aw = anchor @ warp
        h2_aa = np.sum((aw[:, None, :] - aw[None, :, :]) ** 2, axis=-1)
        K_aa = (
            (amp[0] ** 2) * np.exp(-h2_aa / (2.0 * scales[0] ** 2))
            + (amp[1] ** 2) * np.exp(-h2_aa / (2.0 * scales[1] ** 2))
            + (amp[2] ** 2) * (kind[:M, None] == kind[None, :M])
            + (amp[3] ** 2) * (lane[:M, None] == lane[None, :M])
            + eff_noise[:M, :M]
        )
        L_aa = np.linalg.cholesky(K_aa + 1e-8 * np.eye(M))

        lo, hi = aw.min(0) - 0.35, aw.max(0) + 0.35
        gxx, gyy = np.meshgrid(np.linspace(lo[0], hi[0], 25), np.linspace(lo[1], hi[1], 25))
        grid_w = np.stack([gxx.ravel(), gyy.ravel()], axis=-1)
        h2_ga = np.sum((grid_w[:, None, :] - aw[None, :, :]) ** 2, axis=-1)
        k_sp_ga = (
            (amp[0] ** 2) * np.exp(-h2_ga / (2.0 * scales[0] ** 2))
            + (amp[1] ** 2) * np.exp(-h2_ga / (2.0 * scales[1] ** 2))
        )
        W_sp = np.linalg.solve(L_aa.T, np.linalg.solve(L_aa, k_sp_ga.T))
        pred_sp = W_sp.T @ x_dec[:M]
        a_var = float(amp[0] ** 2 + amp[1] ** 2 + amp[2] ** 2 + amp[3] ** 2)

        R0 = np.zeros((Q, 2), dtype=np.float64)
        for qi in range(Q):
            idx = M + qi
            k_ns = (
                (amp[2] ** 2) * (kind[idx] == kind[:M]).astype(np.float64)
                + (amp[3] ** 2) * (lane[idx] == lane[:M]).astype(np.float64)
            )
            w_ns = np.linalg.solve(L_aa.T, np.linalg.solve(L_aa, k_ns))
            mu_p = pred_sp + (w_ns @ x_dec[:M])[None, :]
            quad_k = np.sum(k_sp_ga * W_sp.T, axis=1) + 2.0 * (k_sp_ga @ w_ns) + float(k_ns @ w_ns)
            var_p = np.maximum(a_var + eff_noise[idx, idx] - quad_k, 1e-4)
            res2 = np.mean((x_dec[idx][None, :] - mu_p) ** 2, axis=1)
            R0[qi] = grid_w[int(np.argmin(np.log(var_p) + res2 / var_p))]

        R0 = np.clip(R0 @ np.linalg.inv(warp), -0.92, 0.92)

        K_nonsp = (
            (amp[2] ** 2) * (kind[:, None] == kind[None, :])
            + (amp[3] ** 2) * (lane[:, None] == lane[None, :])
        )
        anchor_t = torch.tensor(anchor, dtype=torch.float64)
        x_t = torch.tensor(x, dtype=torch.float64)
        warp_t = torch.tensor(warp, dtype=torch.float64)
        mix_t = torch.tensor(mix, dtype=torch.float64)
        read2_t = torch.tensor(read ** 2, dtype=torch.float64)
        fixed_K = torch.tensor(K_nonsp + np.diag(noise ** 2), dtype=torch.float64)
        a0_2, a1_2 = float(amp[0] ** 2), float(amp[1] ** 2)
        inv2s0, inv2s1 = 0.5 / float(scales[0] ** 2), 0.5 / float(scales[1] ** 2)

        R_param = torch.tensor(R0, dtype=torch.float64, requires_grad=True)

        def nll():
            Z = torch.cat([anchor_t, R_param], dim=0)
            Zw = Z @ warp_t
            d = Zw.unsqueeze(1) - Zw.unsqueeze(0)
            h2 = (d * d).sum(-1)
            K = a0_2 * torch.exp(-h2 * inv2s0) + a1_2 * torch.exp(-h2 * inv2s1) + fixed_K
            Sig = mix_t @ K @ mix_t.T + torch.diag(read2_t)
            L = torch.linalg.cholesky(Sig)
            logdet = 2.0 * torch.log(torch.diag(L)).sum()
            sol = torch.linalg.solve_triangular(L, x_t, upper=False)
            return 0.5 * G * (logdet + (sol * sol).sum() / G)

        opt = torch.optim.LBFGS(
            [R_param], lr=1.0, max_iter=45, history_size=20, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            loss = nll()
            loss.backward()
            return loss

        opt.step(closure)
        return R_param.detach().numpy().copy()
