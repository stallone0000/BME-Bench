"""Naive decoupled denoiser: OLS scan + raw count barycenter, no mix deconv, no 1->0 inversion."""
import numpy as np
import torch
from torch import nn
from models.self_attention import SelfAttention


def _phi(v):
    return np.stack([np.ones_like(v), np.sin(6.0 * v), np.cos(6.0 * v), np.sin(12.0 * v)], axis=-1)


def _apply_shear(xy, theta):
    xp = xy[:, 0] + _phi(xy[:, 1]) @ theta[0]
    yp = xy[:, 1] + _phi(xp) @ theta[1]
    return np.stack([xp, yp], axis=-1)


def _inv_shear(xy, theta):
    y = xy[:, 1] - _phi(xy[:, 0]) @ theta[1]
    x = xy[:, 0] - _phi(y) @ theta[0]
    return np.stack([x, y], axis=-1)


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.self_attn = SelfAttention(data)
        self.r0 = None
        self.b_est = None
        self.c_est = None
        self.grid = np.linspace(-0.6, 0.6, 24)
        self.Phi = _phi(self.grid)

    def _ols_theta(self, scan):
        th, _, _, _ = np.linalg.lstsq(self.Phi, scan, rcond=None)
        return th.T

    def forward(self, frame):
        if frame.t == 8:
            self.r0 = self.self_attn.encode(frame.node_features)
            return np.clip(self.r0, -1.0, 1.0)
        if frame.t in (7, 6, 5):
            if self.b_est is None:
                cap = frame.captures[0]
                th1 = self._ols_theta(cap["scan"])
                b0 = _apply_shear(self.r0, th1)
                c = cap["count"].astype(np.float64)
                ws = c.sum(axis=1)
                bary = np.where(ws[:, None] > 0, (c @ b0) / np.maximum(ws[:, None], 1.0), b0)
                self.b_est = np.clip(0.5 * b0 + 0.5 * bary, -1.0, 1.0)
            return self.b_est.copy()
        if frame.t in (4, 3, 2):
            if self.c_est is None:
                cap2 = frame.captures[1]
                th2 = self._ols_theta(cap2["scan"])
                c0 = _apply_shear(self.r0, th2)
                c = cap2["count"].astype(np.float64)
                ws = c.sum(axis=1)
                bary = np.where(ws[:, None] > 0, (c @ c0) / np.maximum(ws[:, None], 1.0), c0)
                self.c_est = np.clip(0.5 * c0 + 0.5 * bary, -1.0, 1.0)
            return self.c_est.copy()
        # t == 1: no 1->0 diffusion inversion, just return un-sheared average
        cap1, cap2 = frame.captures
        th1 = self._ols_theta(cap1["scan"])
        th2 = self._ols_theta(cap2["scan"])
        k = float(cap1["recoil"])
        r_est = (k * _inv_shear(self.b_est, th1) + _inv_shear(self.c_est, th2)) / (1.0 + k)
        return np.clip(r_est, -1.0, 1.0)
