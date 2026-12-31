"""Joint complex drift estimation and local parametric tissue recovery."""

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


def profile(p, X, Y):
    amp, x, y, l, r, s = p.T[:, :, None, None]
    a = (X - x) * np.exp(-l)
    b = (Y - y) * np.exp(-r)
    u = a - s * b
    f = np.exp(-0.5 * (u * u + b * b))
    z = amp * f
    jac = np.stack(
        [
            f,
            z * u * np.exp(-l),
            z * (b - s * u) * np.exp(-r),
            z * u * a,
            z * (b - s * u) * b,
            z * u * b,
        ],
        -1,
    )
    return z, jac


def fit(prior, maps, mask, kspace, boxes):
    h, w = prior.shape
    keep = mask > 0
    phase = prior / np.maximum(abs(prior), 1e-8)
    obs = hybrid(kspace[:, :, keep]) - encode(maps * prior)[:, :, keep]
    field = Field(prior, maps, keep)
    c, _, k = obs.shape
    obs = obs.transpose(1, 0, 2).reshape(h, c * k).copy()

    def clean(data):
        z = field.remove(data.reshape(h, c, k).transpose(1, 0, 2))
        return z.transpose(1, 0, 2).reshape(h, c * k)

    size = boxes[0, 2] - boxes[0, 0]
    Y, X = np.mgrid[:size, :size] - size // 2
    rows = boxes[:, 1, None] + np.arange(size)
    cols = boxes[:, 0, None] + np.arange(size)
    ix = rows[:, :, None], cols[:, None, :]
    # Per-readout encoding, including reference phase.
    F = encode(np.eye(w))[:, keep]
    A = (
        (maps * phase)[:, ix[0], ix[1]].transpose(1, 2, 0, 3)[:, :, :, None, :]
        * F[cols].transpose(0, 2, 1)[:, None, None, :, :]
    ).reshape(len(rows), size, c * k, size)

    def synth(z):
        result = np.zeros_like(obs)
        np.add.at(result, rows, (A @ z[..., None])[..., 0])
        return result

    # Jointly unmix overlapping readouts before picking local maxima.
    dirty = np.zeros(ix[0].shape[:2] + (size,))
    resid = clean(obs)
    for row in np.unique(rows):
        j, r = np.where(rows == row)
        block = np.concatenate(A[j, r, :, 2:-2], axis=1)
        normal = (block.conj().T @ block).real
        rhs = (block.conj().T @ resid[row]).real
        raw = np.linalg.solve(normal + 0.018 * np.eye(len(rhs)), rhs)
        dirty[j, r, 2:-2] = raw.reshape(len(j), -1)
    blur = gaussian_filter(dirty, (0, 0.75, 0.75))
    index = abs(blur[:, 3:-3, 3:-3]).reshape(len(rows), -1).argmax(1)
    cy, cx = np.unravel_index(index, (size - 6, size - 6))
    peak = blur[np.arange(len(rows)), cy + 3, cx + 3]
    p = np.stack(
        [
            np.sign(peak) * 0.16,
            cx + 3 - size // 2,
            cy + 3 - size // 2,
            peak * 0 + 0.22,
            peak * 0 + 0.32,
            peak * 0,
        ],
        1,
    )
    eye = np.eye(6)
    for i in range(18):
        z, J = profile(p, X, Y)
        residual = clean(obs - synth(z))
        if i == 10 and np.count_nonzero(p[:, 0]) < 4:
            # Re-seed unresolved foci after cancelling stronger aliases.
            corr = (A.conj().swapaxes(-1, -2) @ residual[rows, ..., None]).real[..., 0]
            score = gaussian_filter(corr, (0, 0.75, 0.75))
            for j in np.flatnonzero(p[:, 0] == 0):
                y, x = np.unravel_index(abs(score[j, 4:-4, 4:-4]).argmax(), (size - 8,) * 2)
                val = score[j, y + 4, x + 4]
                if abs(val) > 0.003:
                    p[j] = [0.14 * np.sign(val), x + 4 - size // 2, y + 4 - size // 2, 0.2, 0.3, 0]
            continue
        L = (A @ J).reshape(len(rows), -1, 6)
        LH = L.conj().transpose(0, 2, 1)
        g = (LH @ residual[rows].reshape(len(rows), -1, 1)).real
        gram = (LH @ L).real
        damp = 0.09 if i < 5 else 0.012
        step = np.linalg.solve(gram + damp * eye * (gram + 0.01), g)[..., 0]
        p += 0.91 * np.clip(
            step,
            np.array([-0.14, -0.8, -0.8, -0.45, -0.45, -0.55]),
            [0.14, 0.8, 0.8, 0.45, 0.45, 0.55],
        )
        p = np.clip(p, [-0.35, -3.5, -3.5, -0.8, -0.8, -2.3], [0.35, 3.5, 3.5, 0.95, 0.95, 2.3])
        if i >= 5:
            p[abs(p[:, 0]) < 0.055, 0] = 0.0
    z = profile(p, X, Y)[0]
    clean(obs - synth(z))
    signal = prior + field.image()
    patches = np.zeros((len(rows), h, w), dtype=np.complex64)
    patches[np.arange(len(rows))[:, None, None], *ix] = z * phase[ix]
    return torch.from_numpy(signal.astype("complex64")), torch.from_numpy(patches)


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
