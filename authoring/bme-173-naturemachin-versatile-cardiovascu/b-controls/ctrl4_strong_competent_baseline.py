"""Control 4: Strong competent baseline (exact diffmodel + full Bayesian HMM over all states,
   but drops shunt dump, pickup/retry backlog feedback, previous-raw tap, and single-use reserve)."""
import math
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
        self.num_steps = 50
        self.beta = np.linspace(0.0001 ** 0.5, 0.5 ** 0.5, 50) ** 2
        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.register_buffer("alpha_torch", torch.tensor(self.alpha).float().unsqueeze(1).unsqueeze(1))
        raw = np.fromfile(Path(__file__).with_name("weights.bin"), "<f4")
        pos = 0
        for v in self.diffmodel.state_dict().values():
            end = pos + v.numel()
            v.copy_(torch.from_numpy(raw[pos:end]).view_as(v))
            pos = end
        self.eval()
        self._tbl = None
        self._bel = None
        self._t = 0

    def generate(self, packet):
        target = int(packet["target"])
        chs = [int(c) for c in packet["channels"]]
        atlas = np.asarray(packet["atlas"], dtype=np.float64)
        gap = np.asarray(packet["gap"], dtype=bool)
        probe = np.asarray(packet["probe"], dtype=np.float32)
        K, C, _ = atlas.shape
        R = probe.shape[0]
        rest = target in chs
        mode = 3 if rest else target
        mask = torch.full((256, 256), float("-inf"), dtype=torch.float32)
        for s in range(4):
            mask[s * 64 : (s + 1) * 64, s * 64 : (s + 1) * 64] = 0.0
            for c in chs:
                mask[s * 64 : (s + 1) * 64, c * 64 : (c + 1) * 64] = 0.0
        paths = np.zeros((K, R, 7, 64), dtype=np.float32)
        cur = np.broadcast_to(probe[None, :, :], (K, R, 64)).copy()
        paths[:, :, 0, :] = cur
        base = np.zeros((K, R, 256), dtype=np.float32)
        for ci, ch in enumerate(chs):
            sig = atlas[:, ci, :].astype(np.float32).copy()
            if rest and ch == target:
                sig[:, gap] = -2.5
            base[:, :, ch * 64 : (ch + 1) * 64] = sig[:, None, :]
        levels = [48, 40, 32, 24, 16, 8, 0]
        for idx in range(6):
            s, sn = levels[idx], levels[idx + 1]
            inp = base.copy()
            inp[:, :, mode * 64 : (mode + 1) * 64] = cur
            mh = self.diffmodel(
                torch.from_numpy(inp.reshape(K * R, 1, 256)),
                torch.full((K * R,), s, dtype=torch.long),
                mask, mode, target,
            ).numpy().reshape(K, R, 64)
            a_s, a_n = float(self.alpha[s]), float(self.alpha[sn])
            e = (cur.astype(np.float64) - math.sqrt(a_s) * mh.astype(np.float64)) / math.sqrt(1.0 - a_s)
            cur = (math.sqrt(a_n) * mh.astype(np.float64) + math.sqrt(1.0 - a_n) * e).astype(np.float32)
            paths[:, :, idx + 1, :] = cur
        return paths

    def start(self, packet):
        paths = self.generate(packet)
        target = int(packet["target"])
        chs = [int(c) for c in packet["channels"]]
        atlas = np.asarray(packet["atlas"], dtype=np.float64)
        gap = np.asarray(packet["gap"], dtype=bool)
        F = paths[:, :, 6, :].astype(np.float64).copy()
        if target in chs:
            F[:, :, ~gap] = atlas[:, chs.index(target), ~gap][:, None, :]

        K, C, _ = atlas.shape
        N = 16 * C
        R = int(packet["probe"].shape[0])
        G = int(packet["prior"].shape[0])
        D = int(packet["entry"].shape[0])
        H = int(packet["hazard"].shape[2])
        Q = int(packet["capacity"])
        W = int(packet["alarm"])
        Z = W + 1

        raw = np.zeros((G, D, K, C, 64), dtype=np.float64)
        n_idx = np.arange(64)
        for g in range(G):
            for d in range(D):
                for c in range(C):
                    src = n_idx - int(packet["delay"][g, d, c])
                    v = (src >= 0) & (src < 64)
                    buf = np.zeros((K, 64), dtype=np.float64)
                    buf[:, v] = packet["gain"][g, d, c] * atlas[:, c, src[v]]
                    raw[g, d, :, c, :] = buf

        aper = np.zeros((4, G, D, K, N), dtype=np.float64)
        for p in range(4):
            for c in range(C):
                ic = packet["index"][p, c]
                aper[p, :, :, :, 16 * c : 16 * (c + 1)] = 0.5 * (raw[:, :, :, c, ic] + raw[:, :, :, c, ic + 1])

        chol_inv = np.zeros((4, 2, N, N), dtype=np.float64)
        log_norm = np.zeros((4, 2), dtype=np.float64)
        for p in range(4):
            for u in range(2):
                L = np.linalg.cholesky(packet["cov"][p, u])
                chol_inv[p, u] = np.linalg.solve(L, np.eye(N))
                log_norm[p, u] = -0.5 * (N * math.log(2.0 * math.pi) + 2.0 * np.sum(np.log(np.diag(L))))

        # Competent-but-incomplete: ignores dump shunt (dump=0), ignores pickup/retry, ignores tap, ignores reserve
        proj = np.abs(np.einsum("pjn,krn->pjkr", packet["gates"], F))
        I_ch = np.minimum(Q - 1, np.floor(packet["sensitivity"][:, :, None, None, None] * proj[:, None, :, :, :]).astype(np.int64))
        q_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
        a_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
        cnt_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
        scode_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
        for p in range(4):
            for d in range(D):
                for k in range(K):
                    for r in range(R):
                        I0, I1, I2, I3 = I_ch[p, d, :, k, r]
                        for q0 in range(Q):
                            for a0 in range(2):
                                q, a = q0, a0
                                bits = []
                                for Ij in (I0, I1, I2, I3):
                                    # Missing recovery shunt diversion (dump=0)!
                                    tot = q + int(Ij)
                                    bit = 1 if tot >= Q else 0
                                    q = tot - Q * bit
                                    a = bit
                                    bits.append(bit)
                                q_out[p, d, k, r, q0, a0] = q
                                a_out[p, d, k, r, q0, a0] = a
                                cnt_out[p, d, k, r, q0, a0] = sum(bits)
                                scode_out[p, d, k, r, q0, a0] = (bits[0] << 3) | (bits[1] << 2) | (bits[2] << 1) | a0

        # Transition matrices for (g, d, h) and k
        GDH = G * D * H
        T_gdh = np.zeros((4, G, D, H, G, D, H), dtype=np.float64)
        for p in range(4):
            for g0 in range(G):
                for d0 in range(D):
                    for h0 in range(H):
                        hz = packet["hazard"][p, d0, h0]
                        if h0 + 1 < H and hz < 1.0:
                            T_gdh[p, g0, d0, h0, g0, d0, h0 + 1] += 1.0 - hz
                        if hz > 0.0:
                            for d1 in range(D):
                                ch = packet["change"][p, d0, d1]
                                if ch == 0.0:
                                    continue
                                for g1 in range(G):
                                    T_gdh[p, g0, d0, h0, g1, d1, 0] += hz * ch * packet["switch"][p, d1, g0, g1]
        T_gdh_mat = T_gdh.reshape(4, GDH, GDH)

        # Ordinary-service-only 10-beat DP (no reserve bonus=1, no retry)
        p_burst = np.broadcast_to(packet["burstprob"][:, :, None], (4, D, Z)).copy()
        L_nr = np.zeros((4, G, D, H, K, R, Q, 2, Z, 6), dtype=np.float64)
        g_ix = np.arange(G)[:, None, None, None, None, None, None, None]
        d_ix = np.arange(D)[None, :, None, None, None, None, None, None]
        h_ix = np.arange(H)[None, None, :, None, None, None, None, None]
        k_ix = np.arange(K)[None, None, None, :, None, None, None, None]
        r_ix = np.arange(R)[None, None, None, None, :, None, None, None]
        z0_arr = np.arange(Z)[None, None, None, None, None, None, None, :]
        for p_now in range(4):
            V = np.zeros((G, D, H, K, R, Q, 2, Z, 6), dtype=np.float64)
            V[..., 5] = 1.0
            for m in range(10, 0, -1):
                pm = (p_now + m) % 4
                b_idx = (m - 1) // 2
                q1_b = q_out[pm][None, :, None, :, :, :, :, None]
                a1_b = a_out[pm][None, :, None, :, :, :, :, None]
                cnt_b = cnt_out[pm][None, :, None, :, :, :, :, None]
                W_mid = np.zeros_like(V)
                onehot = np.zeros(6, dtype=np.float64)
                onehot[b_idx] = 1.0
                for u in range(2):
                    pu = p_burst[pm] if u == 1 else (1.0 - p_burst[pm])
                    pu_b = pu[None, :, None, None, None, None, None, :, None]
                    srv_b = packet["service"][pm, :, :, u][:, :, None, None, None, None, None, None]
                    demand = z0_arr + cnt_b
                    sent = np.minimum(demand, srv_b)
                    rem = demand - sent
                    lost = rem > W
                    z1 = np.minimum(W, rem)
                    cont = V[g_ix, d_ix, h_ix, k_ix, r_ix, q1_b, a1_b, z1]
                    if np.any(lost):
                        cont = np.where(lost[..., None], onehot, cont)
                    W_mid += pu_b * cont
                W_k = np.einsum("ij,gdhjrqazc->gdhirqazc", packet["cardio"][pm], W_mid)
                V = np.einsum("xy,yz->xz", T_gdh_mat[pm], W_k.reshape(GDH, -1)).reshape(G, D, H, K, R, Q, 2, Z, 6)
            L_nr[p_now] = V

        QA = Q * 2
        E_qac = np.zeros((4, D, K, R, QA * 5, QA), dtype=np.float64)
        for p in range(4):
            for d1 in range(D):
                for k1 in range(K):
                    for r in range(R):
                        for q0 in range(Q):
                            for a0 in range(2):
                                row = (int(q_out[p, d1, k1, r, q0, a0]) * 2 + int(a_out[p, d1, k1, r, q0, a0])) * 5 + int(cnt_out[p, d1, k1, r, q0, a0])
                                E_qac[p, d1, k1, r, row, q0 * 2 + a0] = 1.0
        E_z = np.zeros((4, 2, G, D, Z, 5 * Z), dtype=np.float64)
        for p in range(4):
            for u in range(2):
                for g1 in range(G):
                    for d1 in range(D):
                        srv = int(packet["service"][p, g1, d1, u])
                        for cnt in range(5):
                            for z0 in range(Z):
                                z1 = min(W, max(0, z0 + cnt - srv))
                                E_z[p, u, g1, d1, z1, cnt * Z + z0] = 1.0

        self._tbl = dict(
            K=K, C=C, N=N, R=R, G=G, D=D, H=H, Q=Q, W=W, Z=Z, GDH=GDH,
            aper=aper, chol_inv=chol_inv, log_norm=log_norm,
            p_burst=p_burst, link=np.asarray(packet["link"], dtype=np.float64),
            service=np.asarray(packet["service"], dtype=np.int64),
            cardio=np.asarray(packet["cardio"], dtype=np.float64),
            T_gdh_mat=T_gdh_mat,
            init=np.asarray(packet["init"], dtype=np.float64),
            entry=np.asarray(packet["entry"], dtype=np.float64),
            prior=np.asarray(packet["prior"], dtype=np.float64),
            style=np.asarray(packet["style"], dtype=np.float64),
            q_out=q_out, a_out=a_out, cnt_out=cnt_out, scode_out=scode_out,
            L_nr=L_nr, E_qac=E_qac, E_z=E_z,
        )
        self._bel = None
        self._t = 0
        return paths

    def step(self, y, symbols):
        t = self._t
        p = t % 4
        tbl = self._tbl
        G, D, H, K, R, Q, W, Z = tbl["G"], tbl["D"], tbl["H"], tbl["K"], tbl["R"], tbl["Q"], tbl["W"], tbl["Z"]
        B, N = y.shape[0], tbl["N"]
        M = G * D * K
        QA = Q * 2

        sym = np.asarray(symbols, dtype=np.int64)
        sym_lik = np.ones((B, 2, 16), dtype=np.float64)
        for u in range(2):
            for sc in range(16):
                sym_lik[:, u, sc] = (
                    tbl["link"][p, u, (sc >> 3) & 1, sym[:, 0]]
                    * tbl["link"][p, u, (sc >> 2) & 1, sym[:, 1]]
                    * tbl["link"][p, u, (sc >> 1) & 1, sym[:, 2]]
                    * tbl["link"][p, u, sc & 1, sym[:, 3]]
                )

        # Memoryless (no-tap, no-pickup) Gaussian likelihood
        mu = tbl["aper"][p].reshape(M, N)
        log_ly = np.zeros((B, 2, M), dtype=np.float64)
        for u in range(2):
            ciT = tbl["chol_inv"][p, u].T
            yw = y @ ciT
            mw = mu @ ciT
            d2 = np.sum(yw * yw, axis=1)[:, None] - 2.0 * (yw @ mw.T) + np.sum(mw * mw, axis=1)[None, :]
            log_ly[:, u] = tbl["log_norm"][p, u] - 0.5 * d2
        mx = np.max(log_ly, axis=(1, 2), keepdims=True)
        ly = np.exp(log_ly - mx).reshape(B, 2, G, D, K)

        if t == 0:
            base_w = (
                tbl["prior"][:, None, None, None]
                * tbl["entry"][None, :, None, None]
                * tbl["init"][None, None, :, None]
                * tbl["style"][None, None, None, :]
            )
            bel = np.zeros((B, G, D, H, K, R, Q, 2, Z), dtype=np.float64)
            for u in range(2):
                pu = tbl["p_burst"][0, :, 0] if u == 1 else (1.0 - tbl["p_burst"][0, :, 0])
                for g in range(G):
                    for d in range(D):
                        srv = int(tbl["service"][0, g, d, u])
                        for k in range(K):
                            for r in range(R):
                                q1 = int(tbl["q_out"][0, d, k, r, 0, 0])
                                a1 = int(tbl["a_out"][0, d, k, r, 0, 0])
                                cnt = int(tbl["cnt_out"][0, d, k, r, 0, 0])
                                sc = int(tbl["scode_out"][0, d, k, r, 0, 0])
                                z1 = min(W, max(0, cnt - srv))
                                bel[:, g, d, 0, k, r, q1, a1, z1] += (
                                    base_w[g, d, k, r] * pu[d] * ly[:, u, g, d, k] * sym_lik[:, u, sc]
                                )
        else:
            # Transition (g,d,h) and k cleanly (no-tap!)
            bp = self._bel.reshape(B, tbl["GDH"], -1)
            bp = np.einsum("xy,byz->bxz", tbl["T_gdh_mat"][p].T, bp).reshape(B, G, D, H, K, R, Q, 2, Z)
            bp = np.einsum("ij,bgdhirqaz->bgdhjrqaz", tbl["cardio"][p], bp)

            bel = np.zeros_like(bp)
            sc_idx = tbl["scode_out"][p]
            E_qac_p = tbl["E_qac"][p]
            for u in range(2):
                pu = tbl["p_burst"][p] if u == 1 else (1.0 - tbl["p_burst"][p])
                s_lik = sym_lik[:, u][:, sc_idx]
                pre = bp * ly[:, u, :, :, None, :, None, None, None, None]
                pre *= pu[None, None, :, None, None, None, None, None, :]
                pre *= s_lik[:, None, :, None, :, :, :, :, None]
                pe1 = np.transpose(pre, (2, 4, 5, 6, 7, 0, 1, 3, 8)).reshape(D, K, R, QA, B * G * H * Z)
                mid1 = np.matmul(E_qac_p, pe1).reshape(D, K, R, Q, 2, 5, B, G, H, Z)
                pe2 = np.transpose(mid1, (7, 0, 5, 9, 6, 8, 1, 2, 3, 4)).reshape(G, D, 5 * Z, B * H * K * R * QA)
                out2 = np.matmul(tbl["E_z"][p, u], pe2).reshape(G, D, Z, B, H, K, R, Q, 2)
                bel += np.transpose(out2, (3, 0, 1, 4, 5, 6, 7, 8, 2))

        tot = np.sum(bel, axis=(1, 2, 3, 4, 5, 6, 7, 8), keepdims=True)
        bel /= np.maximum(1e-300, tot)
        self._bel = bel
        self._t = t + 1
        mass = np.sum(bel, axis=(1, 2, 3, 7, 8))
        risk = bel.reshape(B, -1) @ tbl["L_nr"][p].reshape(-1, 6)
        return mass.copy(), risk.copy()
