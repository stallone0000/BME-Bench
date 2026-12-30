# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for scan-conditioned scores.
import numpy as np
from physics import fft2c, ifft2c


def k2wgt(X,W):
    Y = np.multiply(X,W)
    return Y

def wgt2k(X,W,DC):
    Y = np.divide(X,W,out=np.zeros_like(X),where=W!=0)
    Y[W==0] = DC[W==0]
    return Y


def pc_mean(k, band, clean, sigma, adjacent, correct):
    x = k2wgt(k, band)
    grad = (k2wgt(clean, band)-x) * np.minimum(1., band) / sigma**2
    if correct:
        step_size = (0.5*sigma)**2 * 2
        x_mean = x + step_size * grad
    else:
        G = np.sqrt(sigma**2 - adjacent**2)
        f = -G**2 * grad
        x_mean = x - f
    return wgt2k(x_mean, band, k)


# Editable implementation below
from scipy import fft, ndimage
from scipy.sparse.linalg import LinearOperator, cg
from SAKE import PARAMETER_LIMITS, initial_phase


# Aligned triples for second differences along the axes and diagonals.
_TRIPLES = (
    (np.s_[:-2, :], np.s_[1:-1, :], np.s_[2:, :]),
    (np.s_[:, :-2], np.s_[:, 1:-1], np.s_[:, 2:]),
    (np.s_[:-2, :-2], np.s_[1:-1, 1:-1], np.s_[2:, 2:]),
    (np.s_[:-2, 2:], np.s_[1:-1, 1:-1], np.s_[2:, :-2]),
)


class Prior:
    def __init__(self, scan):
        self.shape = h, w = scan['shot'].shape
        r, c = np.indices(self.shape)
        self.coordinates = (r - (h-1)/2, c - (w-1)/2)
        basis = np.stack((np.ones(self.shape), -2*np.pi*(r-h//2)/h,
                          -2*np.pi*(c-w//2)/w), axis=-1)
        self.p = initial_phase(scan, basis)
        active = scan['shot'] >= 0
        self.shot = scan['shot'][active]
        self.coils = np.ascontiguousarray(scan['sens'].transpose(2, 0, 1))
        self.conj_coils = self.coils.conj()
        self.main = np.ascontiguousarray(scan['y'][active].T)
        self.main_basis = basis[active].astype(np.float32)
        self.rows = (r[active] - h//2) % h
        self.cols = (c[active] - w//2) % w
        self.nav = scan['nav'].reshape(len(self.p), 25, len(self.coils)).transpose(0, 2, 1)
        tile = np.s_[h//2-2:h//2+3, w//2-2:w//2+3]
        self.nr = ((r[tile] - h//2) % h).ravel()
        self.nc = ((c[tile] - w//2) % w).ravel()
        self.nav_basis = basis[tile].reshape(25, 3)
        self.noise = np.maximum(scan['noise'], 1e-8).astype(np.float32)
        self.noise_level = np.median(self.noise)
        self.nav_weight = np.float32((self.noise_level / max(scan['nav_noise'], 1e-8))**2)
        self.relative_weight = (self.noise_level / self.noise[:, None])**2
        self.groups = [np.flatnonzero(self.shot == s) for s in range(1, len(self.p))]
        self.scratch = np.empty_like(self.coils)
        self.solution = None

    def encode(self, image):
        return fft.fft2(self.coils * image, axes=(-2, -1), norm='ortho')

    def adjoint(self, spectrum):
        coil_images = fft.ifft2(spectrum, axes=(-2, -1), norm='ortho', overwrite_x=True)
        return np.sum(coil_images * self.conj_coils, axis=0)

    def spatial_model(self, image, iteration):
        """Estimate support, smooth phase, and curvature weights from the image."""
        magnitude = np.abs(image)
        peak = max(.01, float(np.quantile(magnitude, .995)))
        if iteration == 0:
            reference = np.abs(ndimage.gaussian_filter(image, min(self.shape) / 34.))
            reference /= max(1e-8, np.max(reference))
            self.ridge = np.float32(.0003 + .012 *
                                    np.clip((.11 - reference) / .095, 0., 1.))
            self.phase_weight = 0.
            self.phase_modes = None
            self.phase = np.ones(self.shape, dtype=np.complex64)
            self.conj_phase = self.phase
            self.curvature = [(a, b, c, np.full(magnitude[b].shape, .00025, np.float32))
                              for a, b, c in _TRIPLES[:2]]
            return

        sampling = len(self.shot) / magnitude.size
        noise = self.noise_level / np.sqrt(max(.12, sampling))
        small = max(.006 * peak, 3.2 * noise)
        core = ndimage.median_filter(magnitude, size=3) > small
        strong = magnitude > max(.025 * peak, 7 * noise)
        support = ndimage.binary_dilation(core | strong, iterations=1)
        local_peak = ndimage.maximum_filter(magnitude, size=3)
        outside = np.clip((small * 2.5 - local_peak) / (small * 2.), 0., 1.)
        if iteration <= 2:
            self.ridge = .00035 + .13 * (~support) * outside
        else:
            self.ridge = .000005 + (1.1 + 2.5 * outside) * (~support)
        self.ridge = np.asarray(self.ridge, dtype=np.float32)

        self.phase = self.smooth_phase(image, support, peak)
        self.conj_phase = self.phase.conj()
        rotated = image * self.conj_phase
        phase_error = rotated.imag
        phase_scale = ndimage.gaussian_filter(np.abs(phase_error), 2.)
        strength = 1.8 * (noise / (.6 * noise + phase_scale))**2.
        maturity = min(1., iteration / 5.)
        self.phase_weight = np.asarray(maturity * np.clip(strength, .002, 4.),
                                       dtype=np.float32)
        self.phase_root = np.sqrt(self.phase_weight)
        # Unpenalized low-order changes let the observations refine the smooth
        # phase even when the high-frequency quadrature is strongly damped.
        modes = self.phase_design[:, self.low_orders] * (magnitude * self.phase_root).reshape(-1, 1)
        self.phase_modes = np.ascontiguousarray(np.linalg.qr(modes, mode='reduced')[0].T)

        # Gate curvature smoothing by directional edge strength. Additional
        # diagonals let smoothing follow edges at intermediate orientations.
        self.curvature = []
        amplitude = rotated.real
        threshold = np.clip(2.25 * noise, .0015 * peak, .010 * peak)
        smoothing = np.clip(105. * noise / peak, .01, .58) * maturity
        for direction, (a, b, c) in enumerate(_TRIPLES):
            edge = np.maximum(np.abs(amplitude[a] - amplitude[b]),
                              np.abs(amplitude[c] - amplitude[b]))
            amount = smoothing if direction < 2 else .24 * smoothing
            weight = np.float32(amount / (1. + (edge / threshold)**4))
            self.curvature.append((a, b, c, weight))

    def smooth_phase(self, image, support, peak):
        """Fit a smooth complex unit field, weighted by local signal power."""
        if not hasattr(self, 'phase_design'):
            axes = [np.polynomial.chebyshev.chebvander(
                np.linspace(-1., 1., size), 8).astype(np.float32) for size in self.shape]
            orders = [(i, j) for i in range(9) for j in range(9-i)]
            self.phase_design = np.column_stack([
                (axes[0][:, i, None] * axes[1][None, :, j]).ravel() for i, j in orders])
            self.low_orders = [i+j <= 5 for i, j in orders]
            self.phase_penalty = np.float32([1e-6 + 1e-4*((i+j)/8.)**6
                                             for i, j in orders])
        mag = np.abs(image)
        weight = np.where(support & (mag > .025 * peak), mag, 0.).ravel()
        design = self.phase_design
        weighted = design * weight[:, None]
        normal = weighted.T @ weighted
        normal.flat[::len(normal)+1] += self.phase_penalty * max(1., weight @ weight)
        coef = np.linalg.solve(normal, weighted.T @ image.ravel())
        field = (design @ coef).reshape(self.shape)
        phase = field / np.maximum(1e-10, np.abs(field))

        # Remove the average phase ramp before fitting angles. This avoids
        # fitting the harmonics introduced by representing a phase as exp(iθ).
        row_slope = np.angle(np.sum(image[1:] * image[:-1].conj()))
        col_slope = np.angle(np.sum(image[:, 1:] * image[:, :-1].conj()))
        ramp = row_slope * self.coordinates[0] + col_slope * self.coordinates[1]
        unramped = image * np.exp(-1j * ramp)
        offset = np.angle(np.sum(unramped * mag))
        angles = np.angle(unramped * np.exp(-1j * offset)).ravel().astype(np.float32)
        if np.max(np.abs(angles[weight > .1 * peak]), initial=0.) < 2.95:
            coef = np.linalg.solve(normal, weighted.T @ (weight * angles))
            candidate = np.exp(1j * (ramp + offset + (design @ coef).reshape(self.shape)))
            candidate = np.where(support, candidate, phase)
            if np.sum(mag * (image * (candidate - phase).conj()).real) > 0.:
                phase = candidate
        # Weak-signal regions use a local estimate if the fit is poorly determined.
        smoothed = ndimage.gaussian_filter(image, 2.2)
        local = smoothed / np.maximum(1e-10, np.abs(smoothed))
        phase = np.where(np.abs(field) >= .25, phase, local)
        return phase.astype(np.complex64)

    def regularize(self, image, out):
        out += self.ridge * image
        z = image * self.conj_phase
        regularized = np.zeros_like(z)
        if self.phase_modes is not None:
            quad = self.phase_root * z.imag
            smooth = self.phase_modes.T @ (self.phase_modes @ quad.ravel())
            regularized.imag = self.phase_root * (quad - smooth.reshape(self.shape))
        for a, b, c, weight in self.curvature:
            curvature = weight * (z[a] - 2 * z[b] + z[c])
            regularized[a] += curvature
            regularized[b] -= 2 * curvature
            regularized[c] += curvature
        out += self.phase * regularized

    def improve(self, image, iteration):
        """One robust Gauss-Newton update of the image and readout phases."""
        self.spatial_model(image, iteration)
        spectrum = self.encode(image)
        g = np.ascontiguousarray(spectrum[:, self.rows, self.cols])
        ng = np.ascontiguousarray(spectrum[:, self.nr, self.nc])
        main_phase = np.sum(self.main_basis * self.p[self.shot], axis=1)
        nav_phase = self.p @ self.nav_basis.T
        y = self.main * np.exp(-1j * main_phase).astype(np.complex64)
        n = self.nav * np.exp(-1j * nav_phase[:, None, :]).astype(np.complex64)
        delta = y - g

        standardized = np.abs(delta) / self.noise[:, None]
        peripheral = self.shot > 0
        median = np.median(standardized[:, peripheral]) if np.any(peripheral) else 1.
        scale = max(1., median / 1.18)
        if iteration == 0:
            scale = max(scale, 2.5)
        cutoff = max(4.25, 3.15 * scale)
        coherent = np.median(standardized, axis=0)
        # Coherent residuals are often missing image structure during warm-up.
        # A large residual confined to one receiver is evidence for a spike.
        coherent = max(.13, .96 - .16 * iteration) * coherent
        ratio = np.minimum(standardized / np.maximum(cutoff, coherent), 50.)
        exponent = 2 if iteration < 2 else 4 if iteration < 5 else 8
        weights = np.ascontiguousarray(self.relative_weight / (1 + ratio**exponent))
        weights[:, ~peripheral] = self.relative_weight
        nav_weight = self.nav_weight
        if iteration < 2:
            nav_weight /= np.float32(max(1., scale / 2.)**2)

        # Eliminate the three increments of each nonreference shot from the
        # linearized normal equations. Only the image goes into CG.
        blocks = []
        if iteration > 0:
            nav_jac = (ng[..., None] * (1j * self.nav_basis.astype(np.float32))).reshape(-1, 3)
            weighted_nav_jac = nav_weight * nav_jac
            nav_transpose = np.ascontiguousarray(weighted_nav_jac.conj().T)
            nav_normal = (nav_transpose @ nav_jac).real
            damping = 1e-3 if iteration < 3 else 1e-5
            for ids in self.groups:
                jac = g[:, ids, None] * (1j * self.main_basis[ids])
                weighted_jac = (weights[:, ids, None] * jac).reshape(-1, 3)
                transpose = np.ascontiguousarray(weighted_jac.conj().T)
                normal = (transpose @ jac.reshape(-1, 3)).real + nav_normal
                normal.flat[::4] += 1e-8 + damping * np.trace(normal)
                blocks.append((ids, weighted_jac, transpose, np.linalg.inv(normal)))

        def backproject(main, nav):
            store = self.scratch
            store.fill(0)
            store[:, self.rows, self.cols] = main
            store[:, self.nr, self.nc] += nav
            return self.adjoint(store)

        def project_out(main, nav_observations):
            result = weights * main
            combined_nav = nav_weight * np.sum(nav_observations, axis=0)
            for s, (ids, weighted_jac, transpose, inverse) in enumerate(blocks, 1):
                rhs = (transpose @ main[:, ids].ravel() +
                       nav_transpose @ nav_observations[s].ravel()).real
                dp = inverse @ rhs
                result[:, ids] -= (weighted_jac @ dp).reshape(len(self.coils), -1)
                combined_nav -= (weighted_nav_jac @ dp).reshape(ng.shape)
            return result, combined_nav

        nav_delta = n - ng
        penalty = np.zeros_like(image)
        self.regularize(image, penalty)
        rhs = backproject(*project_out(delta, nav_delta)) - penalty

        def operator(flat):
            z = flat.view(np.complex64).reshape(self.shape)
            encoded = self.encode(z)
            main = encoded[:, self.rows, self.cols]
            nav = encoded[:, self.nr, self.nc]
            nav = np.broadcast_to(nav, self.nav.shape)
            out = backproject(*project_out(main, nav))
            self.regularize(z, out)
            return np.ascontiguousarray(out).ravel().view(np.float32)

        diagonal = np.sum(weights, axis=1) / image.size
        diagonal += len(self.p) * nav_weight * 25 / image.size
        diagonal = np.sum(np.abs(self.coils)**2 * diagonal[:, None, None], axis=0)
        diagonal += self.ridge + .025 + .3 * self.phase_weight
        for a, b, c, weight in self.curvature:
            diagonal[a] += weight
            diagonal[b] += 4 * weight
            diagonal[c] += weight
        inv_diag = np.repeat((1. / diagonal).ravel(), 2).astype(np.float32)
        dims = (2*image.size, 2*image.size)
        mat = LinearOperator(dims, matvec=operator, dtype=np.float32)
        pre = LinearOperator(dims, matvec=lambda v: inv_diag * v, dtype=np.float32)
        change, _ = cg(mat, np.ascontiguousarray(rhs).ravel().view(np.float32),
                       M=pre, maxiter=65, rtol=4e-4, atol=0.)
        change = change.view(np.complex64).reshape(self.shape)
        if blocks:
            e = self.encode(change)
            em = delta - e[:, self.rows, self.cols]
            en = nav_delta - e[:, self.nr, self.nc]
            step = np.zeros_like(self.p)
            for s, (ids, _, transpose, inverse) in enumerate(blocks, 1):
                step[s] = inverse @ (transpose @ em[:, ids].ravel() +
                                     nav_transpose @ en[s].ravel()).real
            relax = min(1., .48 / max(.48, np.max(np.abs(step))))
            self.p = np.clip(self.p + relax * step, -PARAMETER_LIMITS, PARAMETER_LIMITS)
        else:
            relax = 1.
        return image + np.float32(relax) * change

    def estimate(self, image, k, band, sigma, step, stage, correct):
        # Refine from coarse to stable support early in the schedule. Reuse
        # the result within each level while pc_mean applies its band weights.
        if self.solution is None:
            self.solution = np.array(image, dtype=np.complex64)
            self.iteration = 0
        if stage == 0 and not correct and step in (0, 1, 2, 3, 4, 5, 7, 9, 11, 13):
            passes = 2 if step < 10 else 1
            if step == 0:
                passes = 4
            for _ in range(passes):
                self.solution = self.improve(self.solution, self.iteration)
                self.iteration += 1
            amplitude = np.abs(self.solution)
            self.solution *= np.minimum(1., 1.11 / np.maximum(amplitude, 1e-8))
        return self.solution
