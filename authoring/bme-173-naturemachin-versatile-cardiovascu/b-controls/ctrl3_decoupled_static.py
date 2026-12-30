"""Control 3: Decoupled static single-frame heuristic (uses real diffmodel, ignores temporal/event/reserve coupling)."""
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
        self._st = None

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
        atlas = np.asarray(packet["atlas"], dtype=np.float64)
        K, C, _ = atlas.shape
        R = int(packet["probe"].shape[0])
        G = int(packet["prior"].shape[0])
        D = int(packet["entry"].shape[0])
        Q = int(packet["capacity"])
        N = 16 * C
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
        ci = np.zeros((4, N, N), dtype=np.float64)
        for p in range(4):
            L = np.linalg.cholesky(packet["cov"][p, 0])
            ci[p] = np.linalg.solve(L, np.eye(N))
        self._st = dict(
            t=0, K=K, R=R, G=G, D=D, Q=Q, N=N,
            aper=aper, ci=ci,
            prior=np.asarray(packet["prior"], dtype=np.float64),
            entry=np.asarray(packet["entry"], dtype=np.float64),
            init=np.asarray(packet["init"], dtype=np.float64),
            style=np.asarray(packet["style"], dtype=np.float64),
        )
        return paths

    def step(self, y, symbols):
        st = self._st
        p = st["t"] % 4
        st["t"] += 1
        B = y.shape[0]
        G, D, K, R, Q, N = st["G"], st["D"], st["K"], st["R"], st["Q"], st["N"]
        M = G * D * K
        mu = st["aper"][p].reshape(M, N)
        yw = y @ st["ci"][p].T
        mw = mu @ st["ci"][p].T
        d2 = np.sum(yw * yw, axis=1)[:, None] - 2.0 * (yw @ mw.T) + np.sum(mw * mw, axis=1)[None, :]
        ll = -0.5 * d2
        ll -= np.max(ll, axis=1, keepdims=True)
        w = np.exp(ll).reshape(B, G, D, K)
        pr = st["prior"][:, None, None] * st["entry"][None, :, None] * st["init"][None, None, :]
        w *= pr[None, :, :, :]
        pk = w.sum(axis=(1, 2))
        pk /= pk.sum(axis=1, keepdims=True)
        # Uniform q and prior r (ignores event link and temporal filtering)
        mass = pk[:, :, None, None] * st["style"][None, None, :, None] * np.full((1, 1, 1, Q), 1.0 / Q)
        # Static naive risk (no reserve, no backlog tracking)
        risk = np.tile(np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.75], dtype=np.float64), (B, 1))
        return mass, risk
