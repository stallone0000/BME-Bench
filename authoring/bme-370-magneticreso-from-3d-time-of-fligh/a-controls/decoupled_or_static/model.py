import torch
from torch import nn


class VarNet(nn.Module):
    def __init__(self, scan, state):
        super().__init__()
        self.steps = 32
        self.penalty = float(scan["sigma"]) * 0.55
        self.last = 0.0

    def forward(self, image, gradient, residual, step):
        q = image - gradient
        u = q * (1 - self.penalty / q.abs().clamp_min(1.0e-8)).clamp_min(0)
        u[:, [0, -1]] = 0
        nxt = u + step / (step + 3) * (u - self.last) if step + 1 < self.steps else u
        self.last = u
        return 1.0, q - nxt
