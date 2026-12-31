"""Joint complex drift estimation and local parametric tissue recovery."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


def hybrid(k):
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(k, axes=1), axis=1, norm="ortho"), axes=1)


def encode(x):
    return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x, axes=-1), axis=-1, norm="ortho"), axes=-1)


class Field:
    def __init__(self, prior, maps, keep):
        h, w = prior.shape
        y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
        poly = [x**i * y ** (d - i) for d in range(4) for i in range(d + 1)]
        # Smooth real displacement and complex intensity fields on the prior.
        self.basis = np.stack(
            [img * q for img in (prior, 1j * prior, *np.gradient(prior)) for q in poly]
        )
        B = encode(self.basis[:, None] * maps)[:, :, :, keep].reshape(len(self.basis), -1)
        self.dual = np.linalg.solve((B.conj() @ B.T).real + 0.002 * np.eye(len(B)), B.conj())
        self.B = B

    def remove(self, obs):
        self.coef = (self.dual @ obs.ravel()).real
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
    prior = prior.astype(complex)
    phase = np.exp(1j * np.angle(prior))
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

    n = len(rows)
    dirty = np.zeros((n, size, size), complex)
    resid = clean(obs)
    for row in np.unique(rows):
        j, r = np.where(rows == row)
        block = np.concatenate(A[j, r, :, 2:-2], axis=1)
        normal = block.conj().T @ block
        rhs = block.conj().T @ resid[row]
        raw = np.linalg.solve(normal + 0.018 * np.eye(len(rhs)), rhs)
        dirty[j, r, 2:-2] = raw.reshape(len(j), -1)
    dirty = np.concatenate([dirty.real, dirty.imag])
    A = np.concatenate([A, 1j * A])
    rows = np.tile(rows, (2, 1))

    def synth(z):
        result = np.zeros_like(obs)
        np.add.at(result, rows, (A @ z[..., None])[..., 0])
        return result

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
    # Coupled real Gauss-Newton fit. Individual foci share readout
    # rows with their quadrature counterparts and folded neighbours.
    for i in range(16):
        z, J = profile(p, X, Y)
        residual = clean(obs - synth(z))
        L = A @ J
        LH = L.conj().transpose(0, 1, 3, 2)
        g = (LH @ residual[rows, ..., None]).real.sum(1).ravel()
        gram = np.zeros((2 * n, 6, 2 * n, 6))
        for j in range(2 * n):
            for k2 in range(j + 1):
                shift = rows[k2, 0] - rows[j, 0]
                if abs(shift) >= size:
                    continue
                start, end = max(0, shift), min(size, size + shift)
                block = (LH[j, start:end] @ L[k2, start - shift : end - shift]).real.sum(0)
                gram[j, :, k2, :] = block
                gram[k2, :, j, :] = block.T
        gram = gram.reshape(12 * n, 12 * n)
        damp = 0.09 if i < 5 else 0.009
        step = np.linalg.solve(gram + np.diag(damp * (gram.diagonal() + 0.01)), g)
        bound = np.array([0.14, 0.88, 0.88, 0.42, 0.42, 0.55])
        p += 0.92 * np.clip(step.reshape(-1, 6), -bound, bound)
        p = np.clip(p, [-0.5, -3.5, -3.5, -0.8, -0.8, -2.3], [0.5, 3.5, 3.5, 0.95, 0.95, 2.3])
        if i >= 5:
            p[abs(p[:, 0]) < 0.038, 0] = 0.0
        if i in (6, 11):
            # Restore missed components after subtracting overlapping peaks.
            z = profile(p, X, Y)[0]
            res = clean(obs - synth(z))
            corr = (A.conj().swapaxes(-1, -2) @ res[rows, ..., None]).real[..., 0]
            score = gaussian_filter(corr, (0, 0.75, 0.75))
            for j in np.flatnonzero(p[:, 0] == 0):
                y, x = np.unravel_index(abs(score[j, 4:-4, 4:-4]).argmax(), (size - 8,) * 2)
                val = score[j, y + 4, x + 4]
                if abs(val) > 0.004:
                    p[j] = [0.10 * np.sign(val), x + 4 - size // 2, y + 4 - size // 2, 0.2, 0.3, 0]
    # Refine curved ridges and asymmetric shoulders by damped local
    # third-order shape modes. Include tangent directions for refitting.
    z, J = profile(p, X, Y)
    _, x, y, l, r, shear = p.T[:, :, None, None]
    v = (Y - y) * np.exp(-r)
    u = (X - x) * np.exp(-l) - shear * v
    modes = np.stack(
        [z * (u**3 - 1.5 * u), z * (v**3 - 1.5 * v), z * v * (u * u - 0.5), z * u * (v * v - 0.5)],
        axis=-1,
    )
    L = np.concatenate([J, modes], axis=-1)
    L[p[:, 0] == 0] = 0
    design = A @ L
    dual = design.conj().swapaxes(-1, -2)
    penalty = np.array([0.002] * 6 + [0.008] * 4)
    gram = (dual @ design).real.sum(1) + np.diag(penalty)
    for _ in range(4):
        res = clean(obs - synth(z))
        rhs = (dual @ res[rows, ..., None]).real.sum(1)
        coeff = np.linalg.solve(gram, rhs)
        z += 0.72 * (L @ coeff[:, None])[..., 0]
    clean(obs - synth(z))
    signal = prior + field.image()
    signal[ix] += 1j * z[n:] * phase[ix]
    patches = np.zeros((n, h, w), dtype=np.complex64)
    patches[np.arange(n)[:, None, None], *ix] = z[:n] * phase[ix]
    return torch.from_numpy(signal.astype("complex64")), torch.from_numpy(patches)


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        bg, self.patch = fit(prior.numpy(), maps.numpy(), mask.numpy(), kspace.numpy(), boxes.numpy())
        self.center = bg + self.patch.sum(0)
        self.energy = self.patch.abs().square().sum((1, 2)).clamp(min=0.001)

        # Compensate the engine's noise amplification in weakly encoded
        # modes while leaving tightly measured modes near the observations.
        from physics import MulticoilMRI

        op = MulticoilMRI(maps[None], mask)
        err = op.adjoint(kspace[None] - op.forward(self.center))
        for _ in range(2):
            err -= op.adjoint(op.forward(err))
        self.base = self.center - 10 * err[0, 0]
        self.gains = [torch.full_like(self.energy, 0.45) for _ in range(2)]

    def start(self):
        delta = 0.45 * self.patch.sum(0)
        return torch.stack((self.base + delta, self.base - delta))

    def update(self, step, proposal, image, grad):
        # Estimate achieved regional contrast after the actual CG correction.
        # Local gain estimates compensate for slice-specific transfer and crosstalk.
        j = step % 2
        sign = 1 - 2 * j
        response = sign * ((image - self.center) * self.patch.conj()).real.sum((1, 2)) / self.energy
        old = self.gains[j]
        factor = (response / 0.45).clamp(0.22, 0.95)
        new = (old + (0.2 - response) / factor).clamp(0.15, 0.97)
        self.gains[j] = new
        return self.base + sign * (new[:, None, None] * self.patch).sum(0)
