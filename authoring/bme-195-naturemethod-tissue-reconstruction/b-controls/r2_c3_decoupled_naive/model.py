"""Control 3 (decoupled naive): uses panel estimate + OLS shear, ignores barcode spill, optical fringes, carry & coupling."""
import numpy as np
import torch
from torch import nn
from models.sampling import NoiseModel
from models.self_attention import SelfAttention


def _phi_np(v):
    return np.stack([np.ones_like(v), np.sin(6.0 * v), np.cos(6.0 * v), np.sin(12.0 * v)], axis=-1)


def _shear_np(xy, theta):
    xp = xy[:, 0] + _phi_np(xy[:, 1]) @ theta[0]
    yp = xy[:, 1] + _phi_np(xp) @ theta[1]
    return np.stack([xp, yp], axis=-1)


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.self_attn = SelfAttention(data)
        self.origin = data["anchor"].mean(axis=0).astype(np.float64)
        self.M = len(data["anchor"])
        self.Q = len(data["x"]) - self.M
        self.grid = np.linspace(-0.6, 0.6, 24, dtype=np.float64)
        self.Phi_g = _phi_np(self.grid)
        self.nm = NoiseModel(8)
        s0, t1 = torch.tensor([[0]]), torch.tensor([[1]])
        self.a01 = float((self.nm.get_alpha_pos_ts(s0, t1) * self.nm.get_sigma_pos_sq_ratio(s0, t1)).item())
        self.b01 = float(self.nm.get_positions_prefactor(s0, t1).item())
        self.r0 = None
        self.b_hat = None
        self.c_hat = None

    def _fit_theta(self, scan):
        th, _, _, _ = np.linalg.lstsq(self.Phi_g, scan, rcond=None)
        return th.T

    def _pull_counts(self, y0, cap):
        c = cap["count"].astype(np.float64)
        w = c / (c.sum(axis=1, keepdims=True) + 10.0)
        return np.clip(0.85 * y0 + 0.15 * (w @ y0), -1.0, 1.0)

    def forward(self, frame):
        t = frame.t
        if t == 8:
            self.r0 = self.self_attn.encode(frame.node_features)
            return np.clip(self.r0, -1.0, 1.0)
        if t in (7, 6, 5):
            if self.b_hat is None:
                th1 = self._fit_theta(frame.captures[0]["scan"])
                self.b_hat = self._pull_counts(_shear_np(self.r0, th1), frame.captures[0])
            return np.clip(self.b_hat, -1.0, 1.0)
        if t in (4, 3, 2):
            if self.c_hat is None:
                th2 = self._fit_theta(frame.captures[1]["scan"])
                self.c_hat = self._pull_counts(_shear_np(self.r0, th2), frame.captures[1])
            return np.clip(self.c_hat, -1.0, 1.0)
        y1 = frame.positions[0, self.M :].detach().numpy()
        r_ref = self._pull_counts(self.r0, frame.captures[2])
        p1 = self.origin + (r_ref - self.origin - self.a01 * (y1 - self.origin)) / self.b01
        return np.clip(p1, -1.0, 1.0)
