import numpy as np
import torch
from scipy.ndimage import gaussian_filter as blur, shift
from scipy.optimize import minimize
from physics import broadcast_mask, ifft


def learn(scan):
    s = scan["examples"].numpy()
    v = scan["targets"].numpy()
    a = np.linalg.norm(v, axis=1)

    def loss(p):
        b = blur(s, [0, *p])
        return -np.sum(a * b) / np.linalg.norm(b)

    spread = minimize(
        loss,
        np.full(3, 0.55),
        method="Powell",
        bounds=[(0.21, 1.0)] * 3,
        options=dict(xtol=0.01),
    ).x
    h = v.transpose(1, 0, 2, 3, 4).reshape(4, -1)
    cov = h @ h.T
    cov = cov / np.sqrt(cov.diagonal()[:, None] * cov.diagonal())
    return spread, torch.tensor(cov, dtype=torch.complex64)


def align(survey, target, spread):
    a = np.linalg.norm(target.numpy(), axis=0)
    b = blur(survey, spread)

    def loss(p):
        s = shift(b, p, order=1)
        return -np.sum(s * a) / np.linalg.norm(s)

    p = minimize(
        loss,
        np.zeros(3),
        method="Powell",
        bounds=[(-3.0, 3.0)] * 3,
        options=dict(xtol=0.015),
    ).x
    return torch.from_numpy(shift(b, p, order=3).clip(0))


def prepare(scan, measured):
    spread, cov = learn(scan)
    # Discriminate incoherent readouts from vascular energy using peripheral hybrid-space energy.
    m = broadcast_mask(scan["mask"])
    r = (
        torch.fft.ifft(measured, dim=2, norm="ortho")[
            :, :, [measured.shape[2] // 2 + j for j in (0, -1)]
        ]
        .abs()
        .mean((1, 2), keepdim=True)
    )
    weights = (m & (r < max(float(scan["sigma"]) * 1.72, 0.013))).float()
    adj = (ifft(measured * weights) * scan["maps"].conj()).sum(1)
    prior = align(scan["survey"].numpy(), adj.abs(), spread)
    return weights, (prior, cov, spread)
