import torch
from torch import nn
from data import align
from scipy.ndimage import gaussian_filter


def smooth(x, width):
    return torch.from_numpy(
        gaussian_filter(x.numpy(), [0, width, width, width], mode="constant")
    )


class TemporalFusion(nn.Module):
    def __init__(self, scan):
        targets = scan["targets"]
        super().__init__()
        # Relative phase from the common tissue calibration lines.
        mask = scan["mask"].all(0)
        lines = scan["label"][:, :, :, mask].flatten(1)
        self.drift = torch.exp(1j * (lines @ lines[0].conj()).angle())[
            :, None, None, None
        ]
        a = targets.transpose(0, 1).reshape(4, -1)
        a = a[:, a.max(0).values > 0.10]
        a = a / a.norm(dim=0)
        center = torch.arange(4.0).view(1, 4) @ a
        bins = torch.tensor_split(center.flatten().argsort(), 24)
        bank = torch.stack([a[:, b].mean(1) for b in bins])
        self.bank = bank / bank.norm(dim=1, keepdim=True)

    def forward(self, x, project):
        # Estimate common receiver drift before fitting complex bolus curves.
        offsets = self.drift
        x = x * offsets.conj()
        phase = x.sum(0, keepdim=True)
        phase += 2 * smooth(phase, 0.78)
        phase = phase / phase.abs().clamp_min(1.0e-9)
        a = (x * phase.conj()).real.clamp_min(0)
        if project:
            vals, idx = (self.bank @ a.flatten(1)).max(0)
            fit = (self.bank[idx] * vals[:, None]).T.reshape_as(a)
            a = a.lerp(fit, 0.33)
        return a * phase * offsets


class VarNet(nn.Module):
    def __init__(self, scan, state):
        super().__init__()
        self.steps = 48
        prior, self.spread = state
        self.survey = scan["survey"].numpy()
        self.prior = (prior - 0.004).clamp_min(0)[None]
        self.fusion = TemporalFusion(scan)
        self.sigma = float(scan["sigma"])
        self.last = 0.0

    def forward(self, image, gradient, residual, step):
        q = image - 1.18 * gradient
        j = step % 16
        if step == 16:
            # Update anatomical alignment with the first dynamic reconstruction.
            refined = align(self.survey, image.abs(), self.spread)
            self.prior = 0.25 * self.prior + 0.75 * (refined - 0.004).clamp_min(0)[None]
        if j == 0:
            amp = torch.linalg.vector_norm(image, dim=0, keepdim=True)
            scale = torch.maximum(self.prior, amp * 0.65)
            self.scale = scale
            self.penalty = self.sigma * (0.01 + 1.25 / (1 + (scale / 0.022) ** 3))
            self.template = (
                self.prior if step == 0 else 0.67 * self.prior + 0.33 * scale
            )
            self.denom = smooth(self.template.square(), 0.86) + 0.00008
        w = torch.linalg.vector_norm(q, dim=0, keepdim=True).clamp_min(1.0e-7)
        u = q * (1 - self.penalty / w).clamp_min(0)
        pred = self.template * smooth(self.template * u, 0.86) / self.denom
        strength = [0.16, 0.05, 0.015][step // 16] + 0.14 / (
            1 + (self.scale / 0.099) ** 3
        )
        u = self.fusion(u + strength * (pred - u), step >= 5 and (step % 3 == 2))
        u[:, [0, -1]] = 0
        nxt = u + (j / (j + 3)) * (u - self.last) if step + 1 < self.steps else u
        self.last = u
        return 1.18, q - nxt
