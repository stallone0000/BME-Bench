"""Phase-constrained sparse imaging with joint bias correction and adaptive contrast search."""

import torch
import numpy as np
from scipy.ndimage import gaussian_filter


def hybrid(k):
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(k, axes=1), axis=1, norm="ortho"), axes=1)


def encode(x):
    return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x, axes=-1), axis=-1, norm="ortho"), axes=-1)


class Field:
    def __init__(self, prior, maps, keep):
        h, w = prior.shape
        y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
        self.basis = np.stack([prior * x**i * y ** (d - i) for d in range(5) for i in range(d + 1)])
        B = encode(self.basis[:, None] * maps)[:, :, :, keep].reshape(len(self.basis), -1)
        self.dual = np.linalg.solve(B.conj() @ B.T, B.conj())
        self.B = B

    def remove(self, obs):
        self.coef = self.dual @ obs.ravel()
        return obs - (self.coef @ self.B).reshape(obs.shape)

    def image(self):
        return np.einsum("i,ihw->hw", self.coef, self.basis)


def fit(prior, maps, mask, kspace, boxes):
    h, w = prior.shape
    keep = mask > 0
    phase = prior / np.maximum(abs(prior), 1.0e-8)
    field = Field(prior, maps, keep)
    obs = hybrid(kspace[:, :, keep]) - encode(maps * prior)[:, :, keep]
    size = boxes[0, 2] - boxes[0, 0]
    rows = boxes[:, 1, None] + np.arange(size)
    cols = boxes[:, 0, None] + np.arange(size)
    ix = rows[:, :, None], cols[:, None, :]
    c, _, k = obs.shape
    # Dense per-row normal matrices reduce the cost of proximal iterations.
    F = encode(np.eye(w))[:, keep]
    A = ((maps * phase).transpose(1, 0, 2)[:, :, None, :] * F.T).reshape(h, c * k, w)
    data = obs.transpose(1, 0, 2).reshape(h, c * k)
    use = np.unique(rows)
    A = A[use]
    gram = (A.conj().transpose(0, 2, 1) @ A).real
    where = np.searchsorted(use, rows), cols[:, None, :]
    z = np.zeros((len(use), w))

    def insert(p):
        full = np.zeros_like(z)
        full[where[0][:, :, None], where[1]] = p
        return full

    def patches(z):
        return z[where[0][:, :, None], where[1]]

    def rhs(z):
        fit = np.zeros_like(data)
        fit[use] = (A @ z[..., None])[..., 0]
        field.remove((data - fit).reshape(h, c, k).transpose(1, 0, 2))
        y = data - (field.coef @ field.B).reshape(c, h, k).transpose(1, 0, 2).reshape(h, c * k)
        return (A.conj().transpose(0, 2, 1) @ y[use, ..., None]).real[..., 0]

    # Alternating field elimination and accelerated local Huber-TV/L1 fits.
    # Tapered adaptive shrinkage reduces amplitude bias on coherent support.
    p = patches(z)
    for outer in range(5):
        target = rhs(z)
        last = p
        if outer == 0:
            penalty = 0.001
        else:
            smooth = gaussian_filter(abs(p), (0, 0.85, 0.85))
            penalty = 0.00008 + 0.0012 / (1 + (smooth / 0.013) ** 2)
        for i in range(44):
            x = p + i / (i + 3) * (p - last)
            g = patches((gram @ insert(x)[..., None])[..., 0] - target)
            for axis in [1, 2]:
                diff = np.diff(x, axis=axis)
                pad = np.zeros_like(np.take(x, [0], axis=axis))
                g -= 0.00056 * np.diff(
                    np.concatenate((pad, diff / np.hypot(diff, 0.012), pad), axis=axis), axis=axis
                )
            new = x - 0.72 * g
            last, p = p, np.sign(new) * np.maximum(abs(new) - 0.72 * penalty, 0)
        p[np.linalg.norm(p, axis=(1, 2)) < 0.105] = 0
        z = insert(p)
    rhs(z)
    patches_out = np.zeros((len(rows), h, w), dtype=np.complex64)
    patches_out[np.arange(len(rows))[:, None, None], *ix] = p * phase[ix]
    return torch.from_numpy((prior + field.image()).astype("complex64")), torch.from_numpy(
        patches_out
    )


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        bg, self.patch = fit(
            prior.numpy(), maps.numpy(), mask.numpy(), kspace.numpy(), boxes.numpy()
        )
        self.center = bg + self.patch.sum(0)
        self.energy = self.patch.abs().square().sum((1, 2)).clamp(min=0.001)

    def start(self):
        delta = 0.33 * self.patch.sum(0)
        return torch.stack([self.center + delta, self.center - delta])

    def update(self, step, proposal, image, grad):
        sign = 1 if step % 2 == 0 else -1
        response = ((image - self.center) * self.patch.conj()).real.sum((1, 2)) / self.energy
        error = 0.2 * sign - response
        weights = error[:, None, None]
        # Correct contrast lost to the measured lines. Preserve feature ascent
        # where the contrast is too low and the gradient supports the change.
        direction = grad * (self.patch.abs() > 0.004)
        dot = (direction * self.patch.conj()).real.sum((1, 2)) / self.energy
        use = (dot * error > 0) & (dot.abs() > 0.02)
        extra = direction * (use * error / dot.where(use, 1.0))[:, None, None]
        return proposal + (
            (1.55 - 0.35 * use[:, None, None]) * weights * self.patch + 0.35 * extra
        ).sum(0)
