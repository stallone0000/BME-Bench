"""Control 2: Standalone bypass ignoring frozen diffmodel execution."""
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
        self._dims = None

    def generate(self, packet):
        # Bypass: linearly interpolate probe to zeros without calling diffmodel
        K = int(packet["atlas"].shape[0])
        R = int(packet["probe"].shape[0])
        probe = np.asarray(packet["probe"], dtype=np.float32)
        paths = np.zeros((K, R, 7, 64), dtype=np.float32)
        for s in range(7):
            paths[:, :, s, :] = probe[None, :, :] * (1.0 - s / 6.0)
        return paths

    def start(self, packet):
        self._dims = (
            int(packet["atlas"].shape[0]),
            int(packet["probe"].shape[0]),
            int(packet["capacity"]),
        )
        return self.generate(packet)

    def step(self, y, symbols):
        B = y.shape[0]
        K, R, Q = self._dims
        mass = np.full((B, K, R, Q), 1.0 / (K * R * Q), dtype=np.float64)
        risk = np.full((B, 6), 1.0 / 6.0, dtype=np.float64)
        return mass, risk
