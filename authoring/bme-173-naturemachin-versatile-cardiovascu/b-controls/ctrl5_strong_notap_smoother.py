"""Control 5: Strong competent baseline — Full Forward-Backward Smoother ignoring tap carryover + exact DDIM."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from network import Backbone
from ctrl4_strong_causal_filter import _ddim_generate, _raw_ap


class Engine(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = 'cpu'
        config_diff = dict(channels=48, layers=2, nheads=4,
                           diffusion_embedding_dim=48, num_steps=50,
                           beta_start=0.0001, beta_end=0.5, schedule="quad")
        self.diffmodel = Backbone(config_diff, self.device, 256, 1)
        self.num_steps = config_diff["num_steps"]
        self.beta = np.linspace(
            config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
        ) ** 2
        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)
        self.register_buffer('alpha_torch', alpha_torch)
        raw = np.fromfile(Path(__file__).with_name('weights.bin'), '<f4')
        pos = 0
        for v in self.diffmodel.state_dict().values():
            end = pos + v.numel()
            v.copy_(torch.from_numpy(raw[pos:end]).view_as(v))
            pos = end
        self.eval()

    def generate(self, packet):
        return _ddim_generate(self, packet)

    def reconstruct(self, pkt):
        """Standard 1st-order HMM Forward-Backward Smoother (exact g, d, h, cov, burst, but tap=0)."""
        atlas, y = pkt["atlas"], pkt["y"]
        prior, init, cardio = pkt["prior"], pkt["init"], pkt["cardio"]
        entry, hazard, change = pkt["entry"], pkt["hazard"], pkt["change"]
        gain, delay, index = pkt["gain"], pkt["delay"], pkt["index"]
        burstprob, cov = pkt["burstprob"], pkt["cov"]

        B, T, N = y.shape
        K, C, _ = atlas.shape
        G, D, _ = gain.shape
        H = hazard.shape[2]
        M = D * K

        L_chol = np.empty((4, 2, N, N), dtype=np.float64)
        logdet = np.empty((4, 2), dtype=np.float64)
        for p in range(4):
            for u in range(2):
                L = np.linalg.cholesky(cov[p, u])
                L_chol[p, u] = L
                logdet[p, u] = 2.0 * np.sum(np.log(np.diag(L)))
        const = -0.5 * N * np.log(2.0 * np.pi)
        R_ap = _raw_ap(atlas, gain, delay, index)

        y_w = np.empty((T, 2, B, N), dtype=np.float64)
        y_n2 = np.empty((T, 2, B), dtype=np.float64)
        for t in range(T):
            p = t % 4
            yt = y[:, t, :].T
            for u in range(2):
                w = np.linalg.solve(L_chol[p, u], yt).T
                y_w[t, u] = w
                y_n2[t, u] = np.sum(w * w, axis=1)

        log_ev = np.zeros((G, B), dtype=np.float64)
        post_g = np.zeros((G, B, T, K), dtype=np.float64)

        for g in range(G):
            Rw = np.empty((4, 2, M, N), dtype=np.float64)
            r_n2 = np.empty((4, 2, M), dtype=np.float64)
            for p in range(4):
                Rm = R_ap[g, p].reshape(M, N).T
                for u in range(2):
                    w = np.linalg.solve(L_chol[p, u], Rm).T
                    Rw[p, u] = w
                    r_n2[p, u] = np.sum(w * w, axis=1)

            # Standard 1st-order emission per beat (ignores tap carryover)
            E_t = np.empty((T, B, D, K), dtype=np.float64)
            em_max = np.empty((T, B), dtype=np.float64)
            for t in range(T):
                p = t % 4
                ll_u = np.empty((2, B, M), dtype=np.float64)
                for u in range(2):
                    cross = y_w[t, u] @ Rw[p, u].T
                    q = y_n2[t, u][:, None] - 2.0 * cross + r_n2[p, u][None, :]
                    ll_u[u] = const - 0.5 * (logdet[p, u] + q)
                bp = np.repeat(burstprob[p], K)
                w0 = np.where(1.0 - bp > 0, np.log(np.maximum(1.0 - bp, 1e-300)), -np.inf)
                w1 = np.where(bp > 0, np.log(np.maximum(bp, 1e-300)), -np.inf)
                ll = np.logaddexp(ll_u[0] + w0[None, :], ll_u[1] + w1[None, :])
                mx = np.max(ll, axis=1)
                em_max[t] = mx
                E_t[t] = np.exp(ll - mx[:, None]).reshape(B, D, K)

            alpha = np.zeros((T, B, D, H, K), dtype=np.float64)
            scale = np.zeros((T, B), dtype=np.float64)
            a0 = entry[None, :, None] * init[None, None, :] * E_t[0]
            s0 = np.maximum(np.sum(a0, axis=(1, 2)), 1e-300)
            alpha[0, :, :, 0, :] = a0 / s0[:, None, None]
            scale[0] = em_max[0] + np.log(s0)

            for t in range(1, T):
                p = t % 4
                a_new = np.zeros((B, D, H, K), dtype=np.float64)
                if H > 1:
                    surv = alpha[t - 1, :, :, :H - 1, :] * (1.0 - hazard[p, :, :H - 1])[None, :, :, None]
                    a_new[:, :, 1:, :] = np.einsum("bdhi,ij->bdhj", surv, cardio[p]) * E_t[t][:, :, None, :]
                exit_m = np.einsum("bdhk,dh->bdk", alpha[t - 1], hazard[p])
                a_chg = np.einsum("bdi,dc,ij->bcj", exit_m, change[p], cardio[p]) * E_t[t]
                a_new[:, :, 0, :] = a_chg
                st = np.maximum(np.sum(a_new, axis=(1, 2, 3)), 1e-300)
                alpha[t] = a_new / st[:, None, None, None]
                scale[t] = em_max[t] + np.log(st)

            log_ev[g] = np.sum(scale, axis=0)
            beta = np.ones((B, D, H, K), dtype=np.float64)
            gamma = np.empty((T, B, K), dtype=np.float64)
            gamma[T - 1] = np.sum(alpha[T - 1], axis=(1, 2))
            for t in range(T - 1, 0, -1):
                p = t % 4
                bE = beta * E_t[t][:, :, None, :]
                b_prev = np.zeros((B, D, H, K), dtype=np.float64)
                if H > 1:
                    msg_p = np.einsum("ij,bdhj->bdhi", cardio[p], bE[:, :, 1:, :])
                    b_prev[:, :, :H - 1, :] += msg_p * (1.0 - hazard[p, :, :H - 1])[None, :, :, None]
                msg_c = np.einsum("dc,ij,bcj->bdi", change[p], cardio[p], bE[:, :, 0, :])
                b_prev += msg_c[:, :, None, :] * hazard[p][None, :, :, None]
                bn = np.max(b_prev, axis=(1, 2, 3), keepdims=True)
                beta = np.where(bn > 0, b_prev / np.where(bn > 0, bn, 1.0), 1.0)
                ab = alpha[t - 1] * beta
                ab_s = np.sum(ab, axis=(1, 2, 3), keepdims=True)
                gamma[t - 1] = np.sum(np.where(ab_s > 0, ab / np.where(ab_s > 0, ab_s, 1.0), alpha[t - 1]), axis=(1, 2))
            post_g[g] = gamma.transpose(1, 0, 2)

        lw_g = log_ev + np.log(np.maximum(prior, 1e-300))[:, None]
        lw_g -= np.max(lw_g, axis=0, keepdims=True)
        w_g = np.exp(lw_g)
        w_g /= np.sum(w_g, axis=0, keepdims=True)
        mass = np.einsum("gb,gbtk->btk", w_g, post_g)
        mass /= np.sum(mass, axis=-1, keepdims=True)
        return mass, self.generate(pkt)
