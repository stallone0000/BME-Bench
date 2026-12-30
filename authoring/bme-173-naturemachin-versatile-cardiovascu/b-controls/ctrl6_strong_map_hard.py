"""Control 6: Strong competent baseline — Exact Forward-Backward Smoother + Exact DDIM, but MAP/hard decoding."""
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
        """Exact forward-backward smoother followed by hard MAP decoding (one-hot posterior)."""
        atlas, y = pkt["atlas"], pkt["y"]
        prior, init, cardio = pkt["prior"], pkt["init"], pkt["cardio"]
        entry, hazard, change = pkt["entry"], pkt["hazard"], pkt["change"]
        gain, delay, tap = pkt["gain"], pkt["delay"], pkt["tap"]
        index, burstprob, cov = pkt["index"], pkt["burstprob"], pkt["cov"]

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
            for p in range(4):
                Rm = R_ap[g, p].reshape(M, N).T
                for u in range(2):
                    Rw[p, u] = np.linalg.solve(L_chol[p, u], Rm).T
            r_dot = np.einsum("pumn,puvn->pumv", Rw, Rw)
            r_n2 = np.diagonal(r_dot, axis1=2, axis2=3)

            ll0_u = np.empty((2, B, M), dtype=np.float64)
            for u in range(2):
                cross = y_w[0, u] @ Rw[0, u].T
                q = y_n2[0, u][:, None] - 2.0 * cross + r_n2[0, u][None, :]
                ll0_u[u] = const - 0.5 * (logdet[0, u] + q)
            bp0 = np.repeat(burstprob[0], K)
            w0 = np.where(1.0 - bp0 > 0, np.log(np.maximum(1.0 - bp0, 1e-300)), -np.inf)
            w1 = np.where(bp0 > 0, np.log(np.maximum(bp0, 1e-300)), -np.inf)
            ll0 = np.logaddexp(ll0_u[0] + w0[None, :], ll0_u[1] + w1[None, :]).reshape(B, D, K)

            alpha = np.zeros((T, B, D, H, K), dtype=np.float64)
            scale = np.zeros((T, B), dtype=np.float64)
            lp0 = np.log(np.maximum(entry[:, None] * init[None, :], 1e-300)) + ll0
            mx0 = np.max(lp0, axis=(1, 2))
            a0 = np.exp(lp0 - mx0[:, None, None])
            s0 = np.sum(a0, axis=(1, 2))
            alpha[0, :, :, 0, :] = a0 / s0[:, None, None]
            scale[0] = mx0 + np.log(s0)
            E_pair = [None] * T

            for t in range(1, T):
                p = t % 4
                tap_m = np.repeat(tap[p], K)
                omt_m = 1.0 - tap_m
                ll_u = np.empty((2, B, M, M), dtype=np.float64)
                for u in range(2):
                    yr = y_w[t, u] @ Rw[p, u].T
                    ymu = yr[:, :, None] * tap_m[None, None, :] + yr[:, None, :] * omt_m[None, None, :]
                    mun2 = (r_n2[p, u][:, None] * (tap_m ** 2)[None, :]
                            + r_n2[p, u][None, :] * (omt_m ** 2)[None, :]
                            + 2.0 * r_dot[p, u] * (tap_m * omt_m)[None, :])
                    q = y_n2[t, u][:, None, None] - 2.0 * ymu + mun2[None, :, :]
                    ll_u[u] = const - 0.5 * (logdet[p, u] + q)
                bp = np.repeat(burstprob[p], K)
                lw0 = np.where(1.0 - bp > 0, np.log(np.maximum(1.0 - bp, 1e-300)), -np.inf)
                lw1 = np.where(bp > 0, np.log(np.maximum(bp, 1e-300)), -np.inf)
                ll_t = np.logaddexp(ll_u[0] + lw0[None, None, :], ll_u[1] + lw1[None, None, :])
                em = np.max(ll_t, axis=(1, 2))
                Ep = np.exp(ll_t - em[:, None, None])
                E_pair[t] = Ep
                Ep_dk = Ep.reshape(B, D, K, D, K)
                a_new = np.zeros((B, D, H, K), dtype=np.float64)
                if H > 1:
                    surv = alpha[t - 1, :, :, :H - 1, :] * (1.0 - hazard[p, :, :H - 1])[None, :, :, None]
                    Ep_same = Ep_dk[:, np.arange(D), :, np.arange(D), :].transpose(1, 0, 2, 3)
                    W_same = Ep_same * cardio[p][None, None, :, :]
                    a_new[:, :, 1:, :] = np.einsum("bdhi,bdij->bdhj", surv, W_same)
                exit_m = np.einsum("bdhk,dh->bdk", alpha[t - 1], hazard[p]).reshape(B, M)
                T_chg = (change[p][:, None, :, None] * cardio[p][None, :, None, :]).reshape(M, M)
                a_new[:, :, 0, :] = np.einsum("bm,bmn,mn->bn", exit_m, Ep, T_chg).reshape(B, D, K)
                st = np.sum(a_new, axis=(1, 2, 3))
                alpha[t] = a_new / st[:, None, None, None]
                scale[t] = em + np.log(st)

            log_ev[g] = np.sum(scale, axis=0)
            beta = np.ones((B, D, H, K), dtype=np.float64)
            gamma = np.empty((T, B, K), dtype=np.float64)
            gamma[T - 1] = np.sum(alpha[T - 1], axis=(1, 2))
            for t in range(T - 1, 0, -1):
                p = t % 4
                Ep = E_pair[t]
                Ep_dk = Ep.reshape(B, D, K, D, K)
                b_prev = np.zeros((B, D, H, K), dtype=np.float64)
                if H > 1:
                    Ep_same = Ep_dk[:, np.arange(D), :, np.arange(D), :].transpose(1, 0, 2, 3)
                    W_same = Ep_same * cardio[p][None, None, :, :]
                    msg_p = np.einsum("bdij,bdhj->bdhi", W_same, beta[:, :, 1:, :])
                    b_prev[:, :, :H - 1, :] += msg_p * (1.0 - hazard[p, :, :H - 1])[None, :, :, None]
                T_chg = (change[p][:, None, :, None] * cardio[p][None, :, None, :]).reshape(M, M)
                msg_c = np.einsum("bmn,mn,bn->bm", Ep, T_chg, beta[:, :, 0, :].reshape(B, M)).reshape(B, D, K)
                b_prev += msg_c[:, :, None, :] * hazard[p][None, :, :, None]
                bn = np.max(b_prev, axis=(1, 2, 3), keepdims=True)
                beta = b_prev / np.where(bn > 0, bn, 1.0)
                ab = alpha[t - 1] * beta
                gamma[t - 1] = np.sum(ab / np.sum(ab, axis=(1, 2, 3), keepdims=True), axis=(1, 2))
            post_g[g] = gamma.transpose(1, 0, 2)

        lw_g = log_ev + np.log(np.maximum(prior, 1e-300))[:, None]
        lw_g -= np.max(lw_g, axis=0, keepdims=True)
        w_g = np.exp(lw_g)
        w_g /= np.sum(w_g, axis=0, keepdims=True)
        mass = np.einsum("gb,gbtk->btk", w_g, post_g)
        # Hard MAP decision (destroys uncertainty calibration / Energy score / RMS)
        idx = np.argmax(mass, axis=-1)
        hard = np.zeros_like(mass)
        hard[np.arange(B)[:, None], np.arange(T)[None, :], idx] = 1.0
        return hard, self.generate(pkt)
