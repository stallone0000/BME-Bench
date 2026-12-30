"""Multi-coil data consistency extension."""
import numpy as np
from physics import fft2c, ifft2c, im2row, row2im


def project(Krec, ksize, rank):
    """Complex patch subspace, with conjugate transpose on the right."""
    size_data = Krec.shape
    temp = im2row(Krec,ksize)
    size_temp = temp.shape
    A = np.reshape(temp,[size_temp[0],size_temp[1]*size_temp[2]],order = 'F')
    U,S,Vh = np.linalg.svd(A, full_matrices=False)
    A = (U[:,:rank] * S[:rank]) @ Vh[:rank]
    A = np.reshape(A,[size_temp[0],size_temp[1],size_temp[2]],order = 'F')
    return row2im(A,size_data,ksize)


# Editable implementation below
from scipy.optimize import least_squares


PARAMETER_LIMITS = np.array([1.5, 2., 2.])


def navigator_reference(scan, basis):
    h, w = scan['shot'].shape
    tile = np.s_[h//2-2:h//2+3, w//2-2:w//2+3]
    noise = np.maximum(scan['noise'], 1e-8)
    nav_noise = max(scan['nav_noise'], 1e-8)
    main_weight = nav_noise**2 / (noise**2 + nav_noise**2)
    reference = (main_weight * scan['y'][tile] +
                 (1 - main_weight) * scan['nav'][0])
    variance = nav_noise**2 + main_weight * noise**2
    return tile, basis[tile].reshape(-1, 3), reference.reshape(-1, len(noise)), variance


def fit_phase(p, basis, observed, expected, weight, iterations=3):
    """Bounded weighted complex least squares for one readout."""
    if not len(basis):
        return p
    a = np.sum(weight * observed * expected.conj(), axis=1)
    power = np.sum(weight * np.abs(expected)**2, axis=1)
    normal = basis.T @ (power[:, None] * basis)
    normal.flat[::4] += max(1e-16, 1e-9 * np.trace(normal))
    for _ in range(iterations):
        cross = a * np.exp(-1j * (basis @ p))
        delta = np.linalg.solve(normal, basis.T @ cross.imag)
        p = np.clip(p + delta, -PARAMETER_LIMITS, PARAMETER_LIMITS)
        if np.max(np.abs(delta)) < 2e-7:
            break
    return p


def initial_phase(scan, basis):
    _, local_basis, reference, variance = navigator_reference(scan, basis)
    p = np.zeros((len(scan['nav']), 3))
    for s in range(1, len(p)):
        observed = scan['nav'][s].reshape(reference.shape)
        cross = np.sum(observed * reference.conj() / variance, axis=1)
        scale = np.maximum(np.abs(cross), 1e-20)**.5
        target = cross / scale

        def residual(params):
            diff = scale * np.exp(1j * (local_basis @ params)) - target
            return np.concatenate((diff.real, diff.imag))

        start = np.array([np.clip(np.angle(cross.sum()), -1.5, 1.5), 0., 0.])
        p[s] = least_squares(residual, start, bounds=(-PARAMETER_LIMITS, PARAMETER_LIMITS),
                             max_nfev=35, ftol=1e-8).x
    return p


class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis
        self.p = initial_phase(scan, basis)
        self.tile, self.nav_basis, self.anchor, self.nav_variance = navigator_reference(scan, basis)
        self.groups = [np.where(scan['shot'] == s) for s in range(len(self.p))]
        self.noise = np.maximum(scan['noise'], 1e-8)
        self.nav_noise = max(scan['nav_noise'], 1e-8)
        self.gain = np.zeros_like(scan['y'].real)

    def update(self, gen, sigma, step, stage, correct):
        nav_noise = self.nav_noise
        # The reference provides a stable target before the image has settled.
        n = gen[self.tile].reshape(self.anchor.shape)
        anchor_fraction = max(0., .95 - step / 8.)
        n = n + anchor_fraction * (self.anchor - n)
        nav_weight = np.broadcast_to(
            1. / (nav_noise**2 + anchor_fraction * (self.nav_variance - nav_noise**2)),
            n.shape)
        self.gain[self.groups[0]] = .16 if step < 8 else .02
        error = self.noise + .26 * sigma * (1. - min(step / 12., 1.))
        fraction = (.13 if step < 8 else .015) / (1. + (self.noise / max(.45 * sigma, .001))**2)
        for s, group in enumerate(self.groups[1:], 1):
            b = self.basis[group]
            y = self.scan['y'][group]
            g = gen[group]
            nav = self.scan['nav'][s].reshape(n.shape)
            phase = np.exp(1j * (b @ self.p[s]))[:, None]
            residual = np.abs(y - phase * g)
            if len(b):
                model_error = max(0., np.median(residual / error) / 1.25 - 1.)
            else:
                model_error = 0.
            scale = error * (1. + model_error)
            ratio = np.minimum(residual / (4.25 * scale), 50.)
            weight = 1. / (1. + ratio**8)
            self.p[s] = fit_phase(
                self.p[s], np.concatenate((b, self.nav_basis)),
                np.concatenate((y, nav)), np.concatenate((g, n)),
                np.concatenate((weight / scale**2, nav_weight)),
            )
            # Noise and unreliable coil samples get a smaller direct update.
            self.gain[group] = fraction * weight
        return self.p.copy(), self.gain
