"""Robust joint reconstruction of paired sections and detector calibration."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import (
    convolve1d, gaussian_filter, gaussian_filter1d, maximum_filter,
)
from scipy.signal import find_peaks
from scipy.sparse.linalg import LinearOperator, cg

from detector import Response


_PRIOR_STEPS = (0.28, 0.17, 0.09, 0.035)


class _Calibration:
    """Eliminate the calibration columns of a weighted Gauss–Newton step."""

    def __init__(self, weight, slope, drift_penalty, offset_penalty):
        self.weight = weight
        self.slope = slope
        self.cross = (weight * slope).reshape(-1, weight.shape[-1])
        self.drift_diag = (np.sum(weight * slope**2, axis=-1)
                           + drift_penalty).ravel()
        self.normal_cross = self.cross / self.drift_diag[:, None]
        offset_diag = weight.sum(axis=(0, 1)) + offset_penalty
        self.factor = cho_factor(
            np.diag(offset_diag) - self.cross.T @ self.normal_cross,
            check_finite=False,
        )

    def solve(self, sino, drift_rhs=0., offset_rhs=0.):
        drift = (np.sum(sino * self.slope, axis=-1) + drift_rhs).ravel()
        offset = sino.sum(axis=(0, 1)) + offset_rhs
        offset = cho_solve(
            self.factor, offset - drift @ self.normal_cross, check_finite=False
        )
        drift = (drift - self.cross @ offset) / self.drift_diag
        return drift.reshape(self.slope.shape[:2]), offset

    def apply(self, drift, offset):
        return self.slope * drift[..., None] + offset

    def reduced(self, sino):
        weighted = self.weight * sino
        return weighted - self.weight * self.apply(*self.solve(weighted))


class CTReconstructor:
    """Fit the data in latent material space and return scanner-response images."""

    def __init__(self, data):
        self.response = Response(data)
        self.y = np.asarray(data["y"])
        self.valid = np.asarray(data["valid"], dtype=bool)
        self.encoder = np.asarray(data["encoder"], dtype=float)
        self.locked = ~self.valid.any(axis=-1)
        self.n = int(data["n"])
        self.shape = (2, self.n, self.n)
        self.mask = np.asarray(data["mask"], dtype=bool)
        self.support = maximum_filter(self.mask, size=3)
        self.h = float(data["spread"])
        self.kernel = np.array([self.h, 1. - 2. * self.h, self.h])
        sigma = np.asarray(data["sigma"])
        typical = np.median(sigma[self.valid]) if self.valid.any() else 0.006
        self.sigma = np.where(self.valid, np.clip(sigma, typical / 2, typical * 2), typical)
        self.weight = self.valid * (0.006 / self.sigma)**2
        self.latent = np.zeros(self.shape)
        self.last_image = None
        self.prior_corrections = []
        ray_energy = np.stack([
            np.asarray(ray.power(2).sum(axis=0)).reshape(self.n, self.n)
            for ray in self.response.rays
        ])
        self.coverage = ray_energy * self.support * (0.30 * (1. - 2. * self.h)**2)

    def A(self, f):
        return self.response.project(f)

    def AT(self, g):
        return self.response.backproject(g)

    def _blur(self, image):
        return convolve1d(convolve1d(image, self.kernel, axis=-1), self.kernel, axis=-2)

    def _image(self, latent):
        return self._blur(latent) * self.mask

    def _project(self, latent):
        return self.A(self._image(latent * self.support))

    def _backproject(self, sino):
        return self._blur(self.AT(sino) * self.mask) * self.support

    def _regularizer(self, scale, reference):
        latent = self.latent
        horizontal = np.diff(latent, axis=-1)
        vertical = np.diff(latent, axis=-2)
        difference = latent[1] - latent[0]

        # Use coarse edges during initialization, then estimate the latent
        # gradients directly so thin tissue boundaries can remain sharp.
        coarse = max(0., min(1., (scale - 0.018) / 0.22))
        guide = gaussian_filter(latent, (0, 0.75, 0.75))
        horizontal = (1. - coarse) * horizontal + coarse * np.diff(guide, axis=-1)
        vertical = (1. - coarse) * vertical + coarse * np.diff(guide, axis=-2)
        width = max(0.007, 0.3 * scale)
        strength = max(0.20, 0.055 * scale / width**2)
        edge_x = maximum_filter(np.abs(horizontal), size=(1, 3, 3))
        edge_y = maximum_filter(np.abs(vertical), size=(1, 3, 3))
        edge_width = max(0.10, 0.29 - self.h, 3. * scale)
        wx = 0.002 + strength / ((1. + (horizontal / width)**2)
                                * (1. + (edge_x / edge_width)**2))
        wy = 0.002 + strength / ((1. + (vertical / width)**2)
                                * (1. + (edge_y / edge_width)**2))
        wx *= self.support[:, :-1] & self.support[:, 1:]
        wy *= self.support[:-1, :] & self.support[1:, :]

        local_difference = maximum_filter(
            np.abs(gaussian_filter(difference, 0.65)), size=3
        )
        pair_width = max(0.004, 0.28 * scale)
        pair_weight = 0.005 + 12.0 / (1. + (local_difference / pair_width)**2)**1.8
        pair_weight *= self.support
        diff_x = np.diff(difference, axis=-1)
        diff_y = np.diff(difference, axis=-2)
        pair_x = 3. / (1. + (diff_x / max(0.005, width))**2)
        pair_y = 3. / (1. + (diff_y / max(0.005, width))**2)
        pair_x *= self.support[:, :-1] & self.support[:, 1:]
        pair_y *= self.support[:-1, :] & self.support[1:, :]

        # Stabilize the air region and discourage negative attenuation in
        # the latent fit. The output bounds are handled after image response.
        nearby = maximum_filter(latent, size=(1, 3, 3))
        air_width = max(0.023, 0.40 * scale)
        air = (36. if scale < 0.09 else 10.) / (1. + (nearby / air_width)**4)
        if scale <= 0.019:
            air += 18. / (1. + (latent / 0.026)**6)
        negative = np.clip(-latent / (2 * width), 0., 1.) * 18.
        ridge = 0.001 + air + negative
        ridge[:, ~self.support] = 1.
        prior_weight = 0. if reference is None else 0.018

        # Group well supported attenuation levels to constrain smooth
        # changes that could otherwise be explained by a channel offset.
        regions = []
        if scale <= 0.019:
            bins = np.linspace(0., 2.6, 521)
            for index, section in enumerate(latent):
                counts = np.histogram(section[self.support], bins=bins)[0]
                histogram = gaussian_filter1d(counts.astype(float), 2.)
                peaks, _ = find_peaks(histogram, height=1.5, prominence=1.1, distance=5)
                levels = 0.5 * (bins[peaks] + bins[peaks + 1])
                levels = levels[levels > 0.035]
                if not levels.size:
                    continue
                pixels = section.ravel()
                labels = np.argmin(np.abs(pixels[:, None] - levels), axis=1)
                distance = np.abs(pixels - levels[labels])
                local_edge = maximum_filter(section, size=3) + maximum_filter(-section, size=3)
                strength = 1.0 + 6. * np.minimum(1., local_edge.ravel() / 0.16)
                weight = strength / (1. + (distance / 0.023)**6)
                weight[~self.support.ravel()] = 0.
                population = np.bincount(labels, weights=weight, minlength=levels.size)
                regions.append((index, labels, weight, np.maximum(population, 1e-10)))

        def regularize(image):
            result = ridge * image
            dx = wx * np.diff(image, axis=-1)
            dy = wy * np.diff(image, axis=-2)
            result[..., :-1] -= dx
            result[..., 1:] += dx
            result[:, :-1, :] -= dy
            result[:, 1:, :] += dy
            section_change = image[1] - image[0]
            delta = pair_weight * section_change
            ddx = pair_x * np.diff(section_change, axis=-1)
            ddy = pair_y * np.diff(section_change, axis=-2)
            delta[:, :-1] -= ddx
            delta[:, 1:] += ddx
            delta[:-1, :] -= ddy
            delta[1:, :] += ddy
            result[1] += delta
            result[0] -= delta
            for index, labels, weight, population in regions:
                pixels = image[index].ravel()
                means = np.bincount(labels, weights=weight * pixels,
                                    minlength=len(population)) / population
                result[index] += (weight * (pixels - means[labels])).reshape(self.n, self.n)
            if prior_weight:
                result += prior_weight * self._blur(self._image(image)) * self.support
            return result

        diag = ridge + pair_weight
        diag[..., :-1] += wx + pair_x
        diag[..., 1:] += wx + pair_x
        diag[:, :-1, :] += wy + pair_y
        diag[:, 1:, :] += wy + pair_y

        for index, _, weight, _ in regions:
            diag[index] += weight.reshape(self.n, self.n)

        target = 0.
        if reference is not None:
            target = prior_weight * self._blur(reference * self.mask) * self.support
        return regularize, diag, target

    def _step(self, scale, reference, iterations, debias=False):
        response = self.response
        ideal = response.ideal(self._image(self.latent))
        prediction = response.mix(ideal, response.d) + response.b
        residual = self.y - prediction

        # Graduated robust fitting keeps initially misregistered edges in
        # the fit. At the noise floor a redescending weight rejects impulses.
        if scale > 0.052:
            weight = self.weight / np.maximum(1., np.abs(residual) / scale)
        else:
            threshold = (np.maximum(0.026, 3.5 * self.sigma) if debias
                         else np.maximum(0.043, 4.0 * self.sigma))
            ratio = np.abs(residual) / threshold
            taper = np.exp(-np.minimum(40., (ratio / 2.3)**6))
            weight = self.weight * taper / np.maximum(1., ratio)

        slope = response.sensitivity(ideal)
        slope[self.locked] = 0.
        drift_penalty = 0.015 + 0.8 * scale
        offset_penalty = 0.025 + 0.175 * min(1., (scale / 0.045)**3)
        calibration = _Calibration(weight, slope, drift_penalty, offset_penalty)

        data_rhs = weight * residual
        drift_rhs = drift_penalty * (self.encoder - response.d)
        offset_rhs = -offset_penalty * response.b
        calibration_update = calibration.solve(data_rhs, drift_rhs, offset_rhs)
        reduced_rhs = data_rhs - weight * calibration.apply(*calibration_update)
        regularize, diag, target = self._regularizer(scale, reference)
        penalty_rhs = target - regularize(self.latent)
        rhs = self._backproject(reduced_rhs) + (0.20 if debias else 1.) * penalty_rhs

        def normal(vector):
            image = vector.reshape(self.shape)
            fitted = calibration.reduced(self._project(image))
            return (self._backproject(fitted) + regularize(image)).ravel()

        inverse_diag = 1. / (diag + self.coverage + 1e-4)
        size = self.latent.size
        operator = LinearOperator((size, size), matvec=normal, dtype=float)
        preconditioner = LinearOperator(
            (size, size), matvec=lambda v: inverse_diag.ravel() * v, dtype=float
        )
        update, _ = cg(operator, rhs.ravel(), M=preconditioner,
                       rtol=2e-5, maxiter=iterations)
        update = update.reshape(self.shape)
        dd, db = calibration.solve(
            data_rhs - weight * self._project(update), drift_rhs, offset_rhs
        )

        step = min(1., 0.18 / max(0.18, np.max(np.abs(dd))))
        self.latent += step * update
        np.clip(self.latent, -0.22, 2.85, out=self.latent)
        self.latent *= self.support
        response.d = np.clip(response.d + step * dd, -0.4, 0.4)
        response.d[self.locked] = self.encoder[self.locked]
        response.b = np.clip(response.b + step * db, -1.5, 1.5)

    def _prior_input(self, image, stage):
        if stage < 2:
            return image
        # Estimate the prior's displacement from earlier calls. The known
        # stage step sizes shrink toward zero, so only a small correction
        # is required to keep the last output near the data-consistent fit.
        latest = self.prior_corrections[-1]
        previous = self.prior_corrections[-2]
        prediction = latest + 0.5 * (latest - previous)
        smooth = gaussian_filter(prediction, (0., 1.4, 1.4))
        correction = 0.73 * prediction + 0.12 * smooth
        return image - _PRIOR_STEPS[3] * correction

    def apply_data_consistency(self, x, stage):
        """Return the next image and calibration, with tissue-prior controls."""
        if stage:
            displacement = (x - self.last_image) / _PRIOR_STEPS[stage - 1]
            self.prior_corrections.append(displacement)

        schedule = (
            (2.0, 0.8, 0.40, 0.23, 0.135, 0.082, 0.052, 0.037),
            (0.039, 0.031, 0.028, 0.026, 0.024, 0.022, 0.021, 0.019),
            (0.019, 0.017, 0.016, 0.016, 0.016, 0.016),
            (0.016, 0.016, 0.016, 0.016, 0.016, 0.016),
        )
        reference = x if stage else None
        for scale in schedule[stage]:
            self._step(scale, reference, 140 if stage == 0 else 190)

        if stage == 3:
            # Keep the regularized curvature while releasing most of
            # the tissue penalty on the update to reduce calibration bias.
            for _ in range(7):
                self._step(0.016, reference, 220, debias=True)

        image = self._image(self.latent)
        candidate = np.clip(self._prior_input(image, stage), 0., 2.5) * self.mask
        self.last_image = candidate.copy()

        if stage == 0:
            gradients = np.concatenate([
                np.abs(np.diff(self.latent, axis=-1)).ravel(),
                np.abs(np.diff(self.latent, axis=-2)).ravel(),
            ])
            texture = gradients[(gradients > 0.003) & (gradients < 0.08)]
            self.token = int(texture.size > 0 and np.median(texture) > 0.018)
        return candidate, self.response.d.copy(), self.response.b.copy(), self.token, 0.65
