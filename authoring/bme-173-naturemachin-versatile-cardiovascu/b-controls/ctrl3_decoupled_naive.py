"""Wrong Control 3: Decoupled naive baseline (exact diffmodel generate, myopic single-frame sampled-only filter, uniform r/q & static risk)."""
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
        K, _, _ = atlas.shape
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
        self.K = int(packet["atlas"].shape[0])
        self.R = int(packet["probe"].shape[0])
        self.Q = int(packet["capacity"])
        self.G, self.D, self.C = packet["gain"].shape
        self.t = 0
        # Build simple nominal aperture (ignoring tap, burst, event link)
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
        self.ap = np.zeros((4, self.G, self.D, self.K, self.C * 16), dtype=np.float64)
        for p in range(4):
            tmp = np.zeros((self.G, self.D, self.K, self.C, 16), dtype=np.float64)
            for c in range(self.C):
                ix = packet["index"][p, c]
                tmp[:, :, :, c, :] = 0.5 * (raw[:, :, :, c, ix] + raw[:, :, :, c, ix + 1])
            self.ap[p] = tmp.reshape(self.G, self.D, self.K, self.C * 16)
        self.inv_cov0 = np.array([np.linalg.inv(packet["cov"][p, 0]) for p in range(4)])
        return paths

    def step(self, y, symbols):
        B = y.shape[0]
        p = self.t % 4
        # Naive single-frame Gaussian matching ignoring tap, transitions, burst, and event link!
        ap = self.ap[p].reshape(-1, y.shape[1])
        ic = self.inv_cov0[p]
        diff = y[:, None, :] - ap[None, :, :]
        quad = -0.5 * np.einsum("bmn,nk,bmk->bm", diff, ic, diff)
        quad -= quad.max(axis=1, keepdims=True)
        w = np.exp(quad).reshape(B, self.G, self.D, self.K)
        wk = w.sum(axis=(1, 2))
        wk /= wk.sum(axis=1, keepdims=True)
        mass = np.repeat(
            wk[:, :, None, None] * self.pkt["style"][None, None, :, None] * (1.0 / self.Q),
            self.Q,
            axis=3,
        )
        risk = np.full((B, 6), 1.0 / 6.0, dtype=np.float64)
        self.t += 1
        return mass, risk
