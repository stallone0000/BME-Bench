import torch
from data import align
from torch import nn


class VarNet(nn.Module):
    def __init__(self, scan, state):
        super().__init__()
        self.steps = 72
        self.survey = scan["survey"].numpy()
        lines = scan["label"][:, :, :, scan["mask"].all(0)].flatten(1)
        self.drift = torch.exp(1j * (lines @ lines[0].conj()).angle())[
            :, None, None, None
        ]
        self.prior, self.cov, self.spread = state
        self.sigma = float(scan["sigma"])
        self.last = 0.0

    def forward(self, image, gradient, residual, step):
        q = image - gradient
        if step == 24:
            self.prior = 0.5 * self.prior + 0.5 * align(
                self.survey, image.abs(), self.spread
            )
        if step in [0, 24, 48]:
            amp = torch.linalg.vector_norm(image, dim=0)
            scale = torch.maximum(self.prior, amp * 0.72)
            self.penalty = self.sigma * (0.04 + 1.45 / (1 + (scale / 0.025) ** 3))
        w = torch.linalg.vector_norm(q, dim=0).clamp_min(1.0e-7)
        u = q * (1 - self.penalty / w).clamp_min(0)
        # Small temporal covariance regularizer
        u = torch.linalg.solve(
            torch.eye(4, dtype=u.dtype)
            + 0.002 * torch.linalg.inv(self.cov + 0.05 * torch.eye(4)),
            u.flatten(1),
        ).reshape_as(q)
        drift = self.drift
        phasor = drift * torch.exp(1j * (u * drift.conj()).sum(0).angle())
        if step >= 12:
            u = 0.75 * u + 0.25 * phasor * (u * phasor.conj()).real.clamp_min(0)
        u[:, [0, -1]] = 0
        j = step % 24
        nxt = u + (j / (j + 3)) * (u - self.last) if step + 1 < self.steps else u
        self.last = u
        return 1.0, q - nxt
