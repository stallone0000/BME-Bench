"""Probe whether our exact 72 blind pairs are cleanly solvable within CONTRACT.md limits
by a principled general physics solver (adding quadratic radial mode d^2 + robust marks-first init)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates


def smooth(z, sigma):
    if sigma <= 0:
        return z
    return gaussian_filter(z, (sigma, sigma, 0))


def read(z, pos):
    return np.stack(
        [map_coordinates(c, pos[:, ::-1].T, order=1, mode="nearest") for c in np.moveaxis(z, -1, 0)],
        -1,
    )


def fit(b, y, w, penalty):
    left = b.T * w
    return np.linalg.solve(left @ b + np.diag(penalty), left @ y)


def descriptors(scan):
    y, x = np.indices((96, 96))
    xy = np.stack([x, y], -1).astype(float)
    m = scan["mask"]
    p = xy[m]
    k = 2.0 * np.pi / scan["pitch"].astype(float)
    tags = scan["tags"].astype(float)
    complex_tags = tags[..., ::2] + 1j * tags[..., 1::2]
    fixed, ref = complex_tags * np.exp(-1j * k * xy)
    ref = smooth(ref, 2.5)
    ref /= np.maximum(0.1, abs(ref))

    marks = scan["marks"].astype(float)
    loc = tuple(marks[:, :2].astype(int)[:, ::-1].T)
    target = marks[:, 2:] - marks[:, :2]

    c = p.mean(0)
    dx, dy = (xy - c).transpose(2, 0, 1)
    r = np.hypot(dx, dy)
    r_m = r[m]
    r0 = float(np.mean(r_m))
    r_std = max(float(np.std(r_m)), 2.5)
    d = (r - r0) / (2.0 * r_std)
    a = np.arctan2(dy, dx)

    harmonics = [np.ones_like(a)]
    for i in range(1, 9):
        harmonics.extend((np.sin(i * a), np.cos(i * a)))
    # Include constant, linear d, and quadratic d^2 radial modes!
    basis = np.stack(
        harmonics
        + [h * d for h in harmonics[:11]]
        + [h * (d * d) for h in harmonics[:5]],
        -1,
    )
    b = basis[m]
    h = basis[loc]
    freq0 = (np.arange(len(harmonics)) + 1) // 2
    freq1 = (np.arange(11) + 1) // 2
    freq2 = (np.arange(5) + 1) // 2
    reg = np.r_[
        0.05 + 0.002 * freq0**5,
        0.5 + 0.25 * freq1**4,
        1.5 + 0.8 * freq2**4,
    ]

    # Step 1: Robust RANSAC-affine initialization from marks (avoids getting pulled by W contamination!)
    X_aff = np.column_stack([marks[:, 0] - c[0], marks[:, 1] - c[1], np.ones(len(marks))])
    rng = np.random.default_rng(0)
    best_inl = np.ones(len(marks), dtype=bool)
    best_cnt = -1
    best_err = 1e18
    for _ in range(400):
        idx = rng.choice(len(marks), size=3, replace=False)
        A = X_aff[idx]
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        W_aff = np.linalg.solve(A, target[idx])
        err = np.linalg.norm(X_aff @ W_aff - target, axis=1)
        inl = err < 2.4
        cnt = int(inl.sum())
        se = float(err[inl].sum()) if cnt > 0 else 1e18
        if cnt > best_cnt or (cnt == best_cnt and se < best_err):
            best_cnt = cnt
            best_err = se
            best_inl = inl
    W_aff, *_ = np.linalg.lstsq(X_aff[best_inl], target[best_inl], rcond=None)
    u_init = (
        (xy[..., 0] - c[0])[..., None] * W_aff[0]
        + (xy[..., 1] - c[1])[..., None] * W_aff[1]
        + W_aff[2]
    )
    coef = np.stack([fit(b, u_init[m, j], np.ones(b.shape[0]), reg * 0.1) for j in range(2)], -1)

    # Step 2: Coarse-to-fine demodulated circular residual refinement with strong Tukey/Cauchy outlier rejection
    m_f = m.astype(float)[..., None]
    for sigma, steps, stiffness, p_scale in [
        (2.0, 5, 18.0, 0.9),
        (1.0, 5, 5.0, 0.7),
        (0.0, 4, 1.5, 0.65),
    ]:
        if sigma > 0:
            den = np.maximum(smooth(m_f, sigma), 1e-4)
            f = (smooth(fixed * m_f, sigma) / den)[m]
        else:
            f = fixed[m]
        amp = np.abs(f)
        for _ in range(steps):
            pred = b @ coef
            phase = np.angle(f * read(ref, p + pred).conj() * np.exp(-1j * k * pred))
            # Joint cross-channel consistency: reject pixel if EITHER x or y phase residual is large
            # (catches superposed interfering tissue inside dropout W!)
            p_mag2 = np.sum((phase / p_scale) ** 2, axis=1, keepdims=True)
            w_robust = 1.0 / (1.0 + p_mag2**2)
            weights = np.minimum(1.0, (amp / 0.7) ** 2) * w_robust
            t_err2 = np.sum((h @ coef - target) ** 2, axis=1)
            tracks = 2.0 / (1.0 + (t_err2 / 1.5) ** 2)
            coef = np.stack(
                [
                    fit(
                        np.vstack([b, h]),
                        np.r_[pred[:, j] + phase[:, j] / k[j], target[:, j]],
                        np.r_[weights[:, j], tracks],
                        reg * stiffness,
                    )
                    for j in range(2)
                ],
                -1,
            )

    disp = basis @ coef
    disp *= np.clip(r[..., None] / 8.0, 0.0, 1.0)
    return np.stack([xy + disp - 47.5, xy - 47.5]).astype("f")


class FeatureBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, scan):
        channels = torch.from_numpy(descriptors(scan)).permute(0, 3, 1, 2)
        return [F.avg_pool2d(channels, 2), channels]
