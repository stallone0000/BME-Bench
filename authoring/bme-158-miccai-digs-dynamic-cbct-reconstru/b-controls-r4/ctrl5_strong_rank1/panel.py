"""Framewise panel correction and calibrated camera construction."""

import os
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter, convolve


class PanelStream:
    def __init__(self, mix):
        self.mix = mix.astype(float)
        self.history = None
        phi = np.arange(8) * np.pi / 8
        axes = np.stack((np.cos(phi), np.sin(phi)), 1)
        # Leave-one-out optical gauge consensus.
        self.keep = np.array([np.delete(np.arange(8), i) for i in range(8)])
        self.axes = axes
        self.design = axes[self.keep]
        self.inverses = np.linalg.pinv(self.design)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        g = gauge[self.keep]
        candidates = self.inverses @ g[..., None]
        err = (self.design @ candidates)[..., 0] - g
        shift = candidates[np.argmin((err**2).sum(1)), :, 0]
        if np.max(np.abs(self.axes @ shift - gauge)) < 0.85:
            shift = self.axes.T @ gauge / 4
        read = np.exp(-projections.astype(float))
        if self.history is None:
            self.history = np.zeros((2, *read.shape))
            self.dose = np.zeros_like(read)
        r = retain.astype(float)[:, None, None]
        trail = (self.mix * retain) @ self.history.reshape(2, -1)
        flux = (read - trail.reshape(read.shape)) / (1 - self.mix @ retain)
        # Recover missing shared charge with an iterative discrete harmonic
        # extension, before updating the lag stores.
        if invalid.any():
            kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / 4
            for _ in range(8):
                flux[invalid] = convolve(flux, kernel, mode="mirror")[invalid]
        self.history = r * self.history + (1 - r) * flux
        # Deconvolve charge sharing before undoing nonlinear collection.
        if self.mix.sum() > 0:
            q = flux
            for _ in range(6):
                q = (flux - 0.16 * gaussian_filter(q, 2, radius=4, mode="mirror")) / 0.84
            load = 0.65 * self.dose + 0.35 * np.mean(self.dose, axis=0)
            eta = 1 / (1 + (0.14 + 0.18 * soft) * load)
            flux = np.clip(q / np.maximum(eta - 0.095 * q, 0.25), 0, 2)
            self.dose = 0.92 * self.dose + 0.08 * flux
        good = np.abs(monitor - np.median(monitor)) <= 0.012
        mixed = flux / np.mean(monitor[good])
        trans = mixed
        for _ in range(6):
            trans = mixed - scatter * gaussian_filter(1 - trans, 2, radius=4, mode="mirror")
        trans = trans.clip(0.004, 1.3)
        line = -np.log(trans)
        for _ in range(5):
            lo = soft * np.exp(-1.31 * line)
            hi = (1 - soft) * np.exp(-0.79 * line)
            line += (lo + hi - trans) / (1.31 * lo + 0.79 * hi)
        # Stabilize quantum noise before denoising overlapping cosine patches.
        # The highest mixed difference rejects locally linear trends.
        if self.mix.sum() > 0:
            from scipy.ndimage import uniform_filter
            from scipy.fft import dct

            root = np.exp(-0.5 * line)
            lap = convolve(root, np.outer([1, -2, 1], [1, -2, 1]) / 6, mode="mirror")
            noise = max(1e-6, np.median(abs(lap)) / 0.6745)
            n = 4
            basis = dct(np.eye(n), axis=0, norm="ortho")
            transform = np.kron(basis, basis)
            patches = np.lib.stride_tricks.sliding_window_view(
                np.pad(root, n - 1, mode="reflect"), (n, n)
            )
            coeff = patches.reshape(-1, n * n) @ transform.T
            # Continuous attenuation of small AC coefficients.
            ac = coeff[:, 1:]
            scaled = (ac / (1.95 * noise)) ** 2
            ac *= 1 - 1 / (1 + scaled * scaled)
            filtered = (coeff @ transform).reshape(patches.shape)
            h, w = root.shape
            clean = sum(
                filtered[i : i + h, j : j + w, n - 1 - i, n - 1 - j]
                for i in range(n)
                for j in range(n)
            ) / (n * n)
            line = -2 * np.log(clean.clip(0.02, 1))
            line[uniform_filter(line, size=3) < noise] = 0
        return line.clip(min=0).astype("f"), shift.clip(-16, 16).astype("f")


def calibrated_scene(input_npz, output_dir):
    from cbct4d.dataset import Scene

    with np.load(input_npz, allow_pickle=False) as f:
        scan = dict(f)
    stream = PanelStream(scan["mix"])
    panels = zip(
        *(
            scan[key]
            for key in ("projections", "invalid", "gauge", "monitor", "soft", "scatter", "retain")
        )
    )
    lines, offsets = zip(*(stream.step(*args) for args in panels))
    lines, offsets = np.stack(lines), np.stack(offsets)
    np.savez(os.path.join(output_dir, "panel.npz"), mono=lines, shift=offsets)
    scan["offDetector"] = scan["offDetector"] + offsets.T
    scan["projections"] = lines
    with tempfile.NamedTemporaryFile(suffix=".npz") as tmp:
        np.savez(tmp, **scan)
        tmp.flush()
        return Scene(tmp.name, data_device="cuda", shuffle=False)
