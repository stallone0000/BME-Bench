"""Control 4: Strong competent baseline — Exact Causal Forward Filter (all physics exact, no backward smoothing)."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from network import Backbone


def _ddim_generate(engine, packet):
    atlas = packet["atlas"]
    channels = [int(c) for c in packet["channels"]]
    target = int(packet["target"])
    gap = np.asarray(packet["gap"], dtype=bool)
    probe = np.asarray(packet["probe"], dtype=np.float32)
    K, R = atlas.shape[0], probe.shape[0]
    is_rest = target in channels
    mode = 3 if is_rest else target
    borrow = target

    mask = torch.ones((256, 256), dtype=torch.bool)
    for q in range(4):
        mask[q * 64:(q + 1) * 64, q * 64:(q + 1) * 64] = False
        for k in channels:
            mask[q * 64:(q + 1) * 64, k * 64:(k + 1) * 64] = False

    base = torch.zeros((K, R, 1, 256), dtype=torch.float32)
    for ci, ch in enumerate(channels):
        arr = torch.tensor(atlas[:, ci, :], dtype=torch.float32)
        if is_rest and ch == target:
            arr[:, gap] = -2.5
        base[:, :, 0, ch * 64:(ch + 1) * 64] = arr[:, None, :]
    base = base.reshape(K * R, 1, 256)

    levels = (48, 40, 32, 24, 16, 8, 0)
    cur = torch.tensor(probe, dtype=torch.float32)[None, :, None, :].expand(K, R, 1, 64).reshape(K * R, 1, 64).clone()
    out = np.empty((K, R, 7, 64), dtype=np.float32)
    out[:, :, 0, :] = cur.reshape(K, R, 64).numpy()
    for i in range(6):
        s_cur, s_nxt = levels[i], levels[i + 1]
        xin = base.clone()
        xin[:, :, mode * 64:(mode + 1) * 64] = cur
        m = engine.diffmodel(xin, torch.full((K * R,), s_cur, dtype=torch.long), mask, mode, borrow)
        a_cur, a_nxt = float(engine.alpha[s_cur]), float(engine.alpha[s_nxt])
        e = (cur - np.sqrt(a_cur) * m) / np.sqrt(1.0 - a_cur)
        cur = np.sqrt(a_nxt) * m + np.sqrt(1.0 - a_nxt) * e
        out[:, :, i + 1, :] = cur.reshape(K, R, 64).numpy()
    return out


def _raw_ap(atlas, gain, delay, index):
    K, C, _ = atlas.shape
    G, D, _ = gain.shape
    N = 16 * C
    raw = np.zeros((G, D, K, C, 64), dtype=np.float64)
    for g in range(G):
        for d in range(D):
            for c in range(C):
                dl = int(delay[g, d, c])
                gn = float(gain[g, d, c])
                if dl == 0:
                    raw[g, d, :, c, :] = gn * atlas[:, c, :]
                elif dl > 0 and dl < 64:
                    raw[g, d, :, c, dl:] = gn * atlas[:, c, :64 - dl]
                elif dl < 0 and -dl < 64:
                    s = -dl
                    raw[g, d, :, c, :64 - s] = gn * atlas[:, c, s:]
    R_ap = np.empty((G, 4, D, K, N), dtype=np.float64)
    for p in range(4):
        for c in range(C):
            idx = index[p, c]
            R_ap[:, p, :, :, c * 16:(c + 1) * 16] = 0.5 * (raw[:, :, :, c, idx] + raw[:, :, :, c, idx + 1])
    return R_ap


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
        """Exact causal forward filter P(k_t | y_{0:t}) with full physics (no backward pass)."""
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

        log_ev_t = np.zeros((G, T, B), dtype=np.float64)
        filt_g = np.zeros((G, B, T, K), dtype=np.float64)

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

            alpha = np.zeros((B, D, H, K), dtype=np.float64)
            lp0 = np.log(np.maximum(entry[:, None] * init[None, :], 1e-300)) + ll0
            mx0 = np.max(lp0, axis=(1, 2))
            a0 = np.exp(lp0 - mx0[:, None, None])
            s0 = np.sum(a0, axis=(1, 2))
            alpha[:, :, 0, :] = a0 / s0[:, None, None]
            cum_log = mx0 + np.log(s0)
            log_ev_t[g, 0] = cum_log
            filt_g[g, :, 0, :] = np.sum(alpha, axis=(1, 2))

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
                Ep_dk = Ep.reshape(B, D, K, D, K)

                a_new = np.zeros((B, D, H, K), dtype=np.float64)
                if H > 1:
                    surv = alpha[:, :, :H - 1, :] * (1.0 - hazard[p, :, :H - 1])[None, :, :, None]
                    Ep_same = Ep_dk[:, np.arange(D), :, np.arange(D), :].transpose(1, 0, 2, 3)
                    W_same = Ep_same * cardio[p][None, None, :, :]
                    a_new[:, :, 1:, :] = np.einsum("bdhi,bdij->bdhj", surv, W_same)
                exit_m = np.einsum("bdhk,dh->bdk", alpha, hazard[p]).reshape(B, M)
                T_chg = (change[p][:, None, :, None] * cardio[p][None, :, None, :]).reshape(M, M)
                a_new[:, :, 0, :] = np.einsum("bm,bmn,mn->bn", exit_m, Ep, T_chg).reshape(B, D, K)
                s_t = np.sum(a_new, axis=(1, 2, 3))
                alpha = a_new / s_t[:, None, None, None]
                cum_log = cum_log + em + np.log(s_t)
                log_ev_t[g, t] = cum_log
                filt_g[g, :, t, :] = np.sum(alpha, axis=(1, 2))

        # Causal preset weighting P(g | y_{0:t})
        lw = log_ev_t + np.log(np.maximum(prior, 1e-300))[:, None, None]
        lw -= np.max(lw, axis=0, keepdims=True)
        wg = np.exp(lw)
        wg /= np.sum(wg, axis=0, keepdims=True)
        mass = np.einsum("gtb,gbtk->btk", wg, filt_g)
        mass /= np.sum(mass, axis=-1, keepdims=True)
        return mass, self.generate(pkt)
