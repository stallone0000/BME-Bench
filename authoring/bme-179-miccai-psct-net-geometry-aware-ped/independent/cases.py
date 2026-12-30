"""Deterministic thin-shell phantom factory."""

import math
import numpy as np
import torch
import torch.nn.functional as F
from geometry import camera

# Noise, striping, missing fraction, impulses, ghost weight, obliquity,
# bone thickness, band loss, opening count, hardening
REGIMES = [
    (0.38, 0.20, 0.06, 0.04, 0.25, 0.10, 1.35, 0, 12, 0.012),
    (0.53, 0.18, 0.08, 0.04, 0.28, 0.16, 1.26, 0, 16, 0.018),
    (0.42, 0.52, 0.06, 0.04, 0.23, 0.12, 1.32, 0, 11, 0.021),
    (0.41, 0.16, 0.21, 0.06, 0.34, 0.14, 1.33, 0, 15, 0.016),
    (0.40, 0.26, 0.05, 0.12, 0.27, 0.12, 1.27, 0, 14, 0.010),
    (0.44, 0.27, 0.09, 0.04, 0.43, 0.18, 1.39, 0, 13, 0.017),
    (0.46, 0.20, 0.08, 0.05, 0.30, 0.35, 1.27, 0, 12, 0.019),
    (0.39, 0.22, 0.09, 0.04, 0.29, 0.15, 1.04, 0, 13, 0.015),
    (0.42, 0.26, 0.11, 0.05, 0.31, 0.12, 1.34, 4, 12, 0.012),
    (0.44, 0.28, 0.10, 0.06, 0.32, 0.22, 1.35, 0, 21, 0.013),
    (0.41, 0.28, 0.07, 0.06, 0.30, 0.15, 1.30, 0, 12, 0.030),
    (0.48, 0.39, 0.13, 0.07, 0.36, 0.27, 1.18, 2, 16, 0.023),
]
N, D, K = 40, 52, 350


def cuda(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def phantom(rng, thick, count):
    n = N
    h = torch.arange(n, device="cuda") - (n - 1) / 2
    x, y, z = torch.meshgrid(h, h, h, indexing="ij")
    abc = cuda(rng.uniform([13.1, 14.9, 13.2], [14.6, 16.3, 14.9]))
    xyz = (torch.stack((x, y, z)) - cuda(rng.uniform(-0.8, 0.8, (3, 1, 1, 1)))) / abc[
        :, None, None, None
    ]
    x, y, z = xyz
    radius = xyz.norm(dim=0)
    dist = (
        radius - 1 + 0.052 * x * y + 0.06 * z * y * y + float(rng.uniform(-0.05, 0.05)) * x * z
    ) * 14
    width = thick * (1 + 0.14 * y - 0.09 * z + 0.07 * torch.cos(6 * x))
    # Partial volume cortex, tapered at the basal opening.
    tissue = (0.5 + 0.5 * width - dist.abs()).clamp(0, 1) * (0.78 + 0.05 * y - 0.04 * x)
    atlas = tissue * ((z + 0.92) * 9).clamp(0, 1)
    atlas *= (
        (h.abs() < 19)[:, None, None]
        & (h.abs() < 19)[None, :, None]
        & (h.abs() < 19)[None, None, :]
    )
    # Localized cortical density modes and paired inner/outer partial volume changes.
    unit = xyz / radius.clamp_min(0.1)
    active = atlas > 0
    coords = unit[:, active]

    def centers(k):
        j = torch.arange(k, device="cuda")
        w = 1 - 1.88 * (j + 0.5) / k
        t = j * 2.39996323 + float(rng.uniform(0, 6.28))
        return torch.stack(
            (torch.cos(t) * (1 - w * w).sqrt(), torch.sin(t) * (1 - w * w).sqrt(), w), 1
        )

    smooth = torch.exp(8 * ((centers(18) @ coords) - 1))
    wall = torch.exp(5 * ((centers(10) @ coords) - 1)) * dist[active].clamp(-1, 1)
    poles = centers(5)
    horizontal = F.normalize(
        torch.stack((-poles[:, 1], poles[:, 0], torch.zeros_like(poles[:, 0])), 1)
    )
    vertical = torch.linalg.cross(poles, horizontal)
    theta = cuda(rng.uniform(0, math.pi, (5, 1)))
    tangent = horizontal * theta.cos() + vertical * theta.sin()
    normal = torch.linalg.cross(poles, tangent)
    arc = cuda(np.arange(14) - 6.5)[None, :, None] * 0.102

    def paths():
        return (
            poles[:, None, :] * arc.cos()
            + tangent[:, None, :] * arc.sin()
            + normal[:, None, :] * 0.026 * (arc * 9).sin()
        )

    branches = (
        paths()[:, None, :, :]
        + normal[:, None, None, :] * cuda([-2.0, -1.0, 0.0, 1.0, 2.0])[None, :, None, None] * 0.037
    )
    knots = F.normalize(branches.reshape(-1, 3))
    gap = torch.exp((knots @ coords - 1) * 365)
    basis = torch.cat((smooth * 0.085, wall * 0.155, -gap))
    coeff = cuda(rng.normal(0, 0.85, 28)).clamp(-1.85, 1.85)
    opening = cuda(np.zeros(K))
    pick = rng.choice(5, min(5, int(round(count / 3.5))), replace=False)
    for tract in pick:
        length = int(rng.integers(6, 13))
        start = int(tract * 70 + 14 * rng.integers(5) + rng.integers(15 - length))
        opening[start : start + length] = float(rng.uniform(0.52, 0.76))
    modes = atlas.new_zeros((28 + K, n, n, n))
    modes[:, active] = basis * atlas[active]
    texture = cuda(rng.normal(size=(1, 1, n, n, n)))
    texture = F.avg_pool3d(texture, 3, 1, 1).reshape_as(atlas) * 0.085
    truth = atlas * (1 + texture)
    truth[active] += torch.cat((coeff, opening)) @ modes[:, active]
    return atlas, modes, truth.clamp(0, 1)


def move(q, r, c):
    v = q.roll((r, c), (0, 1))
    if r > 0:
        v[:r] = 0
    if r < 0:
        v[r:] = 0
    if c > 0:
        v[:, :c] = 0
    if c < 0:
        v[:, c:] = 0
    return v


def make(index, seed):
    rng = np.random.default_rng(seed)
    sigma, stripe, loss, outlier, ghost, angle, thick, band, count, beta = REGIMES[index]
    sigma *= 0.8
    atlas, modes, truth = phantom(rng, thick, count)
    poses = rng.uniform(-angle, angle, (3, 6))
    poses[:, 3:] *= 9
    poses[:, 0] += [-math.pi / 2, -math.pi / 2, -math.pi / 2 + 0.42]
    poses[:, 2] += [0, math.pi / 2, math.pi / 4]
    cam = camera(N, D, cuda(poses[:2]))
    extra = camera(N, D, cuda(poses[2:]))
    clean = cam(truth[None])[0]
    images = []
    mask = rng.random((2, D, D)) > loss
    for v, p in enumerate(clean):
        k = beta * rng.uniform(0.8, 1.2)
        a = rng.uniform(0.93, 1.07)
        q = a * p / (1 + k * p)
        shifts = rng.uniform(-0.72, 0.72, 2)
        h = q
        for axis, shift in enumerate(shifts):
            h = h.lerp(
                move(h, *((int(np.sign(shift)), 0) if axis == 0 else (0, int(np.sign(shift))))),
                abs(shift),
            )
        while True:
            dr, dc = map(int, rng.integers(-5, 6, 2))
            if max(abs(dr), abs(dc)) >= 3:
                break
        mix = ghost + rng.uniform(-0.025, 0.025)
        y = h.lerp(move(q, dr, dc), mix)
        if band:
            start = int(rng.integers(12, 36))
            mask[v, start : start + band] = False
        bias = stripe * (rng.standard_normal((D, 1)) + rng.standard_normal((1, D)))
        noise = rng.standard_normal((D, D)) * sigma
        bad = rng.random((D, D)) < outlier
        noise[bad] += rng.choice([-1, 1], bad.sum()) * rng.uniform(2, 6, bad.sum())
        images.append(y + cuda(bias + noise))
    valid = cuda(mask).bool()
    data = torch.stack(images).masked_fill(~valid, 0)
    return (cam, data, valid, atlas, modes, sigma), (truth, clean, extra)
