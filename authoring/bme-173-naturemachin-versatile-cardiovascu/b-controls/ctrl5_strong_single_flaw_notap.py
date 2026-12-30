"""Wrong Control 5: Ultra-Strong Single-Flaw Baseline (100% exact on every single equation including exact
4-slot diffmodel, shared burst u coupling, event-link feedback, semi-Markov hazard/switch, exact 5-step DP risk —
omits ONLY previous-raw-buffer tap memory!)."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from network import Backbone


class Engine(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = "cpu"
        config_diff = dict(
            channels=48, layers=2, nheads=4,
            diffusion_embedding_dim=48, num_steps=50,
            beta_start=0.0001, beta_end=0.5, schedule="quad",
        )
        self.diffmodel = Backbone(config_diff, self.device, 256, 1)
        self.num_steps = config_diff["num_steps"]
        self.beta = np.linspace(config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps) ** 2
        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)
        self.register_buffer("alpha_torch", alpha_torch)
        raw = np.fromfile(Path(__file__).with_name("weights.bin"), "<f4")
        pos = 0
        for v in self.diffmodel.state_dict().values():
            end = pos + v.numel()
            v.copy_(torch.from_numpy(raw[pos:end]).view_as(v))
            pos = end
        self.eval()

    def generate(self, packet):
        levels = (48, 40, 32, 24, 16, 8, 0)
        target = int(packet["target"])
        channels = [int(c) for c in packet["channels"]]
        atlas = packet["atlas"]
        gap = packet["gap"]
        probe = packet["probe"]
        K = atlas.shape[0]
        R = probe.shape[0]
        restore = target in channels
        mode = 3 if restore else target

        allowed = np.zeros((4, 4), dtype=bool)
        for q in range(4):
            allowed[q, q] = True
            for c in channels:
                allowed[q, c] = True
        full = np.repeat(np.repeat(allowed, 64, axis=0), 64, axis=1)
        mask = torch.full((256, 256), float("-inf"), dtype=torch.float32)
        mask[torch.from_numpy(full)] = 0.0

        x = torch.zeros((K * R, 1, 256), dtype=torch.float32)
        for ci, c in enumerate(channels):
            vals = atlas[:, ci, :].copy()
            if restore and c == target:
                vals[:, gap] = -2.5
            x[:, 0, c * 64:(c + 1) * 64] = torch.from_numpy(np.repeat(vals, R, axis=0).astype(np.float32))
        cur = torch.from_numpy(np.tile(probe.astype(np.float32), (K, 1)))
        paths = np.zeros((K, R, 7, 64), dtype=np.float32)
        paths[:, :, 0, :] = cur.numpy().reshape(K, R, 64)
        for i in range(6):
            s, sn = levels[i], levels[i + 1]
            x[:, 0, mode * 64:(mode + 1) * 64] = cur
            step_t = torch.full((K * R,), s, dtype=torch.long)
            m = self.diffmodel(x, step_t, mask, mode, target)[:, 0, :]
            a_s, a_sn = float(self.alpha[s]), float(self.alpha[sn])
            e = (cur - (a_s ** 0.5) * m) / ((1.0 - a_s) ** 0.5)
            cur = (a_sn ** 0.5) * m + ((1.0 - a_sn) ** 0.5) * e
            paths[:, :, i + 1, :] = cur.numpy().reshape(K, R, 64)
        return paths

    def start(self, packet):
        paths = self.generate(packet)
        self.pkt = packet
        target = int(packet["target"])
        chs = [int(c) for c in packet["channels"]]
        F = paths[:, :, 6, :].astype(np.float64).copy()
        if target in chs:
            F[:, :, ~packet["gap"]] = packet["atlas"][:, None, chs.index(target), ~packet["gap"]]

        self.G, self.D, self.C = packet["gain"].shape
        self.K = packet["atlas"].shape[0]
        self.R = packet["probe"].shape[0]
        self.H = packet["hazard"].shape[2]
        self.Q = int(packet["capacity"])
        self.N = self.C * 16

        raw = np.zeros((self.G, self.D, self.K, self.C, 64), dtype=np.float64)
        idx_base = np.arange(64)
        for g in range(self.G):
            for d in range(self.D):
                for c in range(self.C):
                    src = idx_base - int(packet["delay"][g, d, c])
                    v = (src >= 0) & (src < 64)
                    if np.any(v):
                        buf = np.zeros((self.K, 64), dtype=np.float64)
                        buf[:, v] = packet["gain"][g, d, c] * packet["atlas"][:, c, src[v]]
                        raw[g, d, :, c, :] = buf
        ap = np.zeros((4, self.G, self.D, self.K, self.C, 16), dtype=np.float64)
        for p in range(4):
            for c in range(self.C):
                ix = packet["index"][p, c]
                ap[p, :, :, :, c, :] = 0.5 * (raw[:, :, :, c, ix] + raw[:, :, :, c, ix + 1])
        self.ap = ap.reshape(4, self.G, self.D, self.K, self.N)

        self.L_inv = np.zeros((4, 2, self.N, self.N), dtype=np.float64)
        self.const_u = np.zeros((4, 2), dtype=np.float64)
        self.w_ap = np.zeros((4, 2, self.G, self.D, self.K, self.N), dtype=np.float64)
        for p in range(4):
            for u in range(2):
                L = np.linalg.cholesky(packet["cov"][p, u])
                Linv = np.linalg.inv(L)
                self.L_inv[p, u] = Linv
                self.const_u[p, u] = -0.5 * (self.N * np.log(2.0 * np.pi) + 2.0 * np.sum(np.log(np.diag(L))))
                self.w_ap[p, u] = np.einsum("ij,gdkj->gdki", Linv, self.ap[p])
        self.norm2 = np.sum(self.w_ap * self.w_ap, axis=-1)

        proj = np.abs(np.einsum("pjn,krn->pjkr", packet["gates"], F))
        scaled = packet["sensitivity"][:, :, None, None, None] * np.transpose(proj, (0, 2, 3, 1))[:, None, :, :, :]
        dep = np.minimum(self.Q - 1, np.floor(scaled)).astype(np.int64)
        self.bits = np.zeros((4, self.D, self.K, self.R, self.Q, 4), dtype=np.int64)
        q_cur = np.broadcast_to(np.arange(self.Q, dtype=np.int64)[None, None, None, None, :], (4, self.D, self.K, self.R, self.Q)).copy()
        for j in range(4):
            tot = q_cur + dep[:, :, :, :, j:j + 1]
            self.bits[:, :, :, :, :, j] = tot // self.Q
            q_cur = tot % self.Q
        self.next_q = q_cur
        self.pulse_count = self.bits.sum(axis=-1)
        self.q_scatter = np.zeros((4, self.D, self.K, self.R, self.Q, self.Q), dtype=np.float64)
        p_ix, d_ix, k_ix, r_ix, q_ix = np.indices((4, self.D, self.K, self.R, self.Q))
        self.q_scatter[p_ix, d_ix, k_ix, r_ix, q_ix, self.next_q] = 1.0

        self.T_gdh = np.zeros((4, self.G, self.D, self.H, self.G, self.D, self.H), dtype=np.float64)
        for p in range(4):
            for d0 in range(self.D):
                for h0 in range(self.H):
                    hz = packet["hazard"][p, d0, h0]
                    if h0 + 1 < self.H:
                        for g0 in range(self.G):
                            self.T_gdh[p, g0, d0, h0, g0, d0, h0 + 1] += 1.0 - hz
                    for d1 in range(self.D):
                        ch = packet["change"][p, d0, d1]
                        if ch > 0.0:
                            for g0 in range(self.G):
                                for g1 in range(self.G):
                                    self.T_gdh[p, g0, d0, h0, g1, d1, 0] += hz * ch * packet["switch"][p, d1, g0, g1]

        # EXACT 5-step DP risk table!
        hit = (self.pulse_count >= int(packet["alarm"])).astype(np.float64)
        T_d1 = self.T_gdh.sum(axis=(4, 6))
        f = np.zeros((5, 4, self.G, self.D, self.H, self.K, self.R, self.Q), dtype=np.float64)
        for pt in range(4):
            p1 = (pt + 1) % 4
            hk = np.einsum("ij,djrl->dirl", packet["cardio"][p1], hit[p1])
            f[0, pt] = np.einsum("abce,eirl->abcirl", T_d1[p1], hk)
        d_ix = np.arange(self.D)[:, None, None, None]
        k_ix = np.arange(self.K)[None, :, None, None]
        r_ix = np.arange(self.R)[None, None, :, None]
        for m in range(1, 5):
            for pt in range(4):
                p1 = (pt + 1) % 4
                nxt = self.next_q[p1]
                f_prev = f[m - 1, p1]
                gathered = np.transpose(f_prev, (1, 3, 4, 5, 0, 2))[d_ix, k_ix, r_ix, nxt]
                gathered = np.transpose(gathered, (4, 0, 5, 1, 2, 3))
                surv = (1.0 - hit[p1])[None, :, None, :, :, :] * gathered
                sk = np.einsum("ij,abcjrl->abcirl", packet["cardio"][p1], surv)
                f[m, pt] = np.einsum("abcdef,defirl->abcirl", self.T_gdh[p1], sk)
        self.risk_tbl = np.zeros((4, self.G, self.D, self.H, self.K, self.R, self.Q, 6), dtype=np.float64)
        for m in range(5):
            self.risk_tbl[..., m] = f[m]
        self.risk_tbl[..., 5] = np.clip(1.0 - self.risk_tbl[..., :5].sum(axis=-1), 0.0, 1.0)

        self.t = 0
        self.post = None
        return paths

    def step(self, y, symbols):
        B = y.shape[0]
        p = self.t % 4
        bp = self.pkt["burstprob"][p]

        # Exact shared burst u coupling, exact event automaton, exact T_gdh/cardio — ONLY omits tap!
        ll_y = np.empty((2, B, self.G, self.D, self.K), dtype=np.float64)
        for u in range(2):
            z = y @ self.L_inv[p, u].T
            z2 = np.sum(z * z, axis=-1)
            dot = np.einsum("bn,gdkn->bgdk", z, self.w_ap[p, u])
            ll_y[u] = self.const_u[p, u] - 0.5 * (z2[:, None, None, None] - 2.0 * dot + self.norm2[p, u][None, ...])
        mx = ll_y.max(axis=(0, 2, 3, 4), keepdims=True)
        ey = np.exp(ll_y - mx)

        L_sym = np.ones((B, 2, self.D, self.K, self.R, self.Q), dtype=np.float64)
        for u in range(2):
            lp = self.pkt["link"][p, u]
            for j in range(4):
                s_col = lp[:, symbols[:, j]].T
                b_j = self.bits[p, :, :, :, :, j]
                L_sym[:, u] *= np.where(
                    b_j[None, ...] == 0,
                    s_col[:, 0, None, None, None, None],
                    s_col[:, 1, None, None, None, None],
                )

        if self.t == 0:
            pr = (
                self.pkt["prior"][:, None, None, None]
                * self.pkt["entry"][None, :, None, None]
                * self.pkt["init"][None, None, :, None]
                * self.pkt["style"][None, None, None, :]
            )
            ev0 = (1.0 - bp)[None, None, :, None, None] * L_sym[:, 0, :, :, :, 0][:, None, :, :, :]
            ev1 = bp[None, None, :, None, None] * L_sym[:, 1, :, :, :, 0][:, None, :, :, :]
            w = pr[None, ...] * (ey[0][..., None] * ev0 + ey[1][..., None] * ev1)
            w /= np.maximum(1e-300, w.sum(axis=(1, 2, 3, 4), keepdims=True))
            post = np.zeros((B, self.G, self.D, self.H, self.K, self.R, self.Q), dtype=np.float64)
            post[:, :, :, 0, :, :, :] = np.einsum("bgdkr,dkrq->bgdkrq", w, self.q_scatter[0, :, :, :, 0, :])
            self.post = post
        else:
            pred = np.einsum("ngdhkrq,gdhABC,kK->nABCKrq", self.post, self.T_gdh[p], self.pkt["cardio"][p])
            ev0 = (1.0 - bp)[None, None, :, None, None, None, None] * L_sym[:, 0][:, None, :, None, :, :, :]
            ev1 = bp[None, None, :, None, None, None, None] * L_sym[:, 1][:, None, :, None, :, :, :]
            comb = pred * (ey[0][:, :, :, None, :, None, None] * ev0 + ey[1][:, :, :, None, :, None, None] * ev1)
            new_post = np.einsum("bgdhkrq,dkrqm->bgdhkrm", comb, self.q_scatter[p])
            new_post /= np.maximum(1e-300, new_post.sum(axis=(1, 2, 3, 4, 5, 6), keepdims=True))
            self.post = new_post

        mass = self.post.sum(axis=(1, 2, 3))
        risk = np.einsum("bgdhkrq,gdhkrqm->bm", self.post, self.risk_tbl[p])
        self.t += 1
        return mass, risk
